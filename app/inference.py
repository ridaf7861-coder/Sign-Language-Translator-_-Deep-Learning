"""
inference.py – turns one video of a single ASL sign into a prediction.

Pipeline (identical to training, Phases 3 and 5b):
    video -> MediaPipe hands + pose (face is not needed: the final model has no face points)
          -> clean (pixels, shoulder normalisation, gap filling) -> 64 frames x 323 numbers
          -> drop the 120 face columns -> 64 x 203 -> standardise with the training mean / std
          -> 1D-CNN -> 100 scores -> top-5 words + energy score
          -> energy >= tau ? known word : "Unknown sign"
"""
import json
import os
import time

import cv2
import numpy as np

import preprocessing as pp

FACE_COLS = slice(201, 321)          # columns of the 40 face points in the 323-number frame vector
MAX_WIDTH = 640                      # larger frames are shrunk first (faster, same normalised landmarks)
MAX_FRAMES = 300                     # about 10 s at 30 fps
FAKE = bool(os.environ.get("FAKE_LANDMARKS"))   # offline tests only: random landmarks instead of MediaPipe
TRIM_MARGIN = 5                      # frames kept before the first / after the last frame with a hand


def drop_face(x):
    keep = np.r_[0:FACE_COLS.start, FACE_COLS.stop:x.shape[-1]]
    return x[..., keep]


def energy_score(logits):
    """Higher = more likely one of the 100 known words (same formula as Phase 6)."""
    m = logits.max(axis=-1, keepdims=True)
    return float((np.log(np.exp(logits - m).sum(axis=-1)) + m[..., 0]).squeeze())


def softmax(logits):
    z = np.exp(logits - logits.max())
    return z / z.sum()


class HandPoseExtractor(pp.Extractor):
    """The Phase 3 extractor without the face landmarker (face points are not used by the final model).
    Hands and pose use exactly the same models and thresholds as in training."""

    def __init__(self, model_paths, use_face=False):
        super().__init__(model_paths)
        self.use_face = use_face

    def _open(self):
        if FAKE:
            return pp.FakeExtractor._open(self)
        if self.use_face:
            return super()._open()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self._mp = mp
        mode = vision.RunningMode.VIDEO
        self._hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths["hand"]), running_mode=mode,
            num_hands=2, min_hand_detection_confidence=pp.HAND_CONF,
            min_hand_presence_confidence=pp.HAND_CONF, min_tracking_confidence=pp.HAND_CONF))
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths["pose"]), running_mode=mode,
            num_poses=1, min_pose_detection_confidence=pp.POSE_CONF,
            min_pose_presence_confidence=pp.POSE_CONF, min_tracking_confidence=pp.POSE_CONF))
        self._face = None

    def _close(self):
        if FAKE:
            return
        for m in (self._hand, self._pose, self._face):
            if m is not None:
                m.close()

    def _detect(self, rgb, timestamp_ms):
        if FAKE:
            return pp.FakeExtractor._detect(self, rgb, timestamp_ms)
        if self.use_face:
            return super()._detect(rgb, timestamp_ms)
        pts = np.full((pp.N_POINTS, 3), np.nan, dtype=np.float32)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        hands = self._hand.detect_for_video(image, timestamp_ms)
        for lms, handedness in zip(hands.hand_landmarks, hands.handedness):
            start = 0 if handedness[0].category_name == "Left" else pp.N_HAND
            if not np.isnan(pts[start, 0]):
                start = pp.N_HAND - start
                if not np.isnan(pts[start, 0]):
                    continue
            pts[start:start + pp.N_HAND] = [[p.x, p.y, p.z] for p in lms]
        pose = self._pose.detect_for_video(image, timestamp_ms)
        if pose.pose_landmarks:
            lm = pose.pose_landmarks[0]
            pts[42:67] = [[lm[i].x, lm[i].y, lm[i].z] for i in pp.POSE_IDX]
        return pts

    def extract_frames(self, video_path, frame_start=1, frame_end=-1, mirror=False):
        """Like Extractor.extract, plus optional left-right flip, shrinking of large frames and a frame cap."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1 <= fps <= 240 else 30.0
        start = max(int(frame_start), 1)
        end = int(frame_end) if int(frame_end) > 0 else 10 ** 9
        frames, index, size = [], 0, None
        self._open()
        try:
            while len(frames) < MAX_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index < start:
                    continue
                if index > end:
                    break
                h, w = frame.shape[:2]
                if w > MAX_WIDTH:
                    frame = cv2.resize(frame, (MAX_WIDTH, int(round(h * MAX_WIDTH / w))), interpolation=cv2.INTER_AREA)
                if mirror:
                    frame = cv2.flip(frame, 1)
                size = frame.shape[1], frame.shape[0]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(self._detect(rgb, int(round((index - 1) * 1000.0 / fps))))
        finally:
            self._close()
            cap.release()
        if not frames:
            raise ValueError("the video has no readable frames")
        return np.stack(frames), size[0], size[1]


def trim_to_hands(raw, margin=TRIM_MARGIN):
    """Cut the still frames before the first and after the last frame where a hand is seen."""
    has_hand = ~np.isnan(raw[:, 0, 0]) | ~np.isnan(raw[:, pp.N_HAND, 0])
    if not has_hand.any():
        return raw
    idx = np.flatnonzero(has_hand)
    return raw[max(idx[0] - margin, 0): idx[-1] + margin + 1]


class SignRecognizer:
    def __init__(self, folder, mediapipe_dir=None):
        import keras
        with open(os.path.join(folder, "config.json")) as f:
            self.config = json.load(f)
        stats = np.load(os.path.join(folder, "stats.npz"))
        self.mean, self.std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)
        self.model = keras.models.load_model(os.path.join(folder, "model.keras"))
        self.glosses = self.config["glosses"]
        self.tau = float(self.config["tau"])
        paths = {} if FAKE else pp.download_models(mediapipe_dir or os.path.join(folder, "mediapipe_models"))
        self.extractor = HandPoseExtractor(paths)
        self.model(np.zeros((1, pp.N_FRAMES, len(self.mean)), np.float32))     # warm-up

    def features(self, video_path, mirror=False, trim=True, frame_start=1, frame_end=-1):
        raw, width, height = self.extractor.extract_frames(video_path, frame_start, frame_end, mirror)
        n_read = len(raw)
        if trim:
            raw = trim_to_hands(raw)
        rates = pp.detection_rates(raw)
        x, used_pose = pp.process(raw, width, height)
        return x, {"frames_read": n_read, "frames_used": len(raw), "width": width, "height": height,
                   "left_hand_seen": rates["det_left_hand"], "right_hand_seen": rates["det_right_hand"],
                   "body_seen": rates["det_pose"], "shoulders_found": bool(used_pose)}

    def predict_features(self, x, top_k=5):
        z = (drop_face(x) - self.mean) / self.std
        logits = np.asarray(self.model(z[None].astype(np.float32), training=False))[0]
        p = softmax(logits)
        order = np.argsort(-p)[:top_k]
        energy = energy_score(logits)
        return {"known": energy >= self.tau, "energy": energy, "tau": self.tau,
                "top": [(self.glosses[i], float(p[i])) for i in order], "logits": logits}

    def predict(self, video_path, mirror=False, trim=True, frame_start=1, frame_end=-1):
        t0 = time.time()
        x, info = self.features(video_path, mirror, trim, frame_start, frame_end)
        t1 = time.time()
        out = self.predict_features(x)
        out.update(info)
        out["no_hands"] = info["left_hand_seen"] == 0 and info["right_hand_seen"] == 0
        out["landmark_seconds"] = round(t1 - t0, 2)
        out["model_ms"] = round(1000 * (time.time() - t1), 1)
        return out
