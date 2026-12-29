"""
preprocessing.py
================
Phase 3 - MediaPipe landmark extraction, cleaning, normalisation and resampling.

Uses the current MediaPipe Tasks API (HandLandmarker, PoseLandmarker, FaceLandmarker).
The old `mp.solutions.holistic` API no longer exists in recent MediaPipe versions.

Per frame we keep 107 points, each with (x, y, z):
    left hand   21 points   rows   0-20
    right hand  21 points   rows  21-41
    pose        25 points   rows  42-66   (MediaPipe pose 0-24: face outline, shoulders, arms, hips)
    face        40 points   rows  67-106  (lips, eyebrows, eyes, nose tip, chin)
Flattened, one frame has 107 x 3 = 321 numbers, plus 2 "hand present" flags = 323 model inputs.

"Left"/"Right" are the labels MediaPipe reports. MediaPipe assumes a mirrored (selfie)
image, so on these non-mirrored videos its "Left" is usually the signer's right hand.
We keep the labels exactly as reported; the live app must feed frames the same way.

Pipeline:
    raw   = Extractor.extract(video)       # (T, 107, 3) in MediaPipe image coordinates, NaN = not detected
    clean = process(raw, width, height)    # (64, 323): pixels -> rare hands dropped -> shoulder-normalised
                                           #            -> gaps filled -> 64 frames, + 2 hand-present flags
"""
import json
import os
import time
import urllib.request

import cv2
import numpy as np

# ------------------------------------------------------------------ layout
N_FRAMES = 64
N_HAND = 21
POSE_IDX = list(range(25))                       # MediaPipe pose landmarks 0-24 (upper body)
FACE_IDX = [
    # outer lips (20)
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    # eyebrows (10)
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # eyes (8)
    33, 133, 159, 145, 362, 263, 386, 374,
    # nose tip, chin (2)
    1, 152,
]
GROUPS = {"left_hand": (0, 21), "right_hand": (21, 42), "pose": (42, 67), "face": (67, 107)}
N_POINTS = 107
N_FEATURES = N_POINTS * 3                        # 321 landmark numbers per frame
N_INPUT = N_FEATURES + 2                         # + left/right "hand present" flags = 323 model inputs
MIN_HAND_RATE = 0.10                             # a hand seen in < 10% of a clip's frames is treated as absent
SHOULDER_L, SHOULDER_R = 42 + 11, 42 + 12        # pose 11 and 12, as rows of the 107-point array

# --------------------------------------------------------------- models
MODEL_URLS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
# Hands in these 320x240 videos are small, so detection thresholds are a little lower than the 0.5 default.
HAND_CONF = 0.3
POSE_CONF = 0.5
FACE_CONF = 0.5


def download_models(model_dir):
    """Download the three MediaPipe model files once (Kaggle: Internet must be ON)."""
    os.makedirs(model_dir, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        path = os.path.join(model_dir, os.path.basename(url))
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def feature_spec():
    """Description of the feature layout, saved next to the data."""
    return {"n_frames": N_FRAMES, "n_points": N_POINTS, "n_features": N_FEATURES,
            "groups": GROUPS, "pose_mediapipe_ids": POSE_IDX, "face_mediapipe_ids": FACE_IDX,
            "n_input": N_INPUT, "extra_columns": {"321": "left_hand_present", "322": "right_hand_present"},
            "coords": ["x", "y", "z"], "min_hand_rate": MIN_HAND_RATE,
            "normalisation": "pixels; centre = median shoulder midpoint; scale = median shoulder width",
            "handedness": "labels as reported by MediaPipe (assumes mirrored input)",
            "thresholds": {"hand": HAND_CONF, "pose": POSE_CONF, "face": FACE_CONF}}


# ------------------------------------------------------------ extraction
class Extractor:
    """Runs hand, pose and face landmarkers on one video at a time (VIDEO mode = smoother tracking)."""

    def __init__(self, model_paths):
        self.model_paths = model_paths

    def _open(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self._mp = mp
        mode = vision.RunningMode.VIDEO
        self._hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths["hand"]), running_mode=mode,
            num_hands=2, min_hand_detection_confidence=HAND_CONF,
            min_hand_presence_confidence=HAND_CONF, min_tracking_confidence=HAND_CONF))
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths["pose"]), running_mode=mode,
            num_poses=1, min_pose_detection_confidence=POSE_CONF,
            min_pose_presence_confidence=POSE_CONF, min_tracking_confidence=POSE_CONF))
        self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths["face"]), running_mode=mode,
            num_faces=1, min_face_detection_confidence=FACE_CONF,
            min_face_presence_confidence=FACE_CONF, min_tracking_confidence=FACE_CONF))

    def _close(self):
        for m in (self._hand, self._pose, self._face):
            m.close()

    def _detect(self, rgb, timestamp_ms):
        """Landmarks of one frame as a (107, 3) array; NaN where a part was not found."""
        pts = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        hands = self._hand.detect_for_video(image, timestamp_ms)
        for lms, handedness in zip(hands.hand_landmarks, hands.handedness):
            start = 0 if handedness[0].category_name == "Left" else N_HAND
            if not np.isnan(pts[start, 0]):              # both hands got the same label:
                start = N_HAND - start                   # put the second one in the other slot
                if not np.isnan(pts[start, 0]):
                    continue
            pts[start:start + N_HAND] = [[p.x, p.y, p.z] for p in lms]

        pose = self._pose.detect_for_video(image, timestamp_ms)
        if pose.pose_landmarks:
            lm = pose.pose_landmarks[0]
            pts[42:67] = [[lm[i].x, lm[i].y, lm[i].z] for i in POSE_IDX]

        face = self._face.detect_for_video(image, timestamp_ms)
        if face.face_landmarks:
            lm = face.face_landmarks[0]
            pts[67:107] = [[lm[i].x, lm[i].y, lm[i].z] for i in FACE_IDX]
        return pts

    def extract(self, video_path, frame_start=1, frame_end=-1):
        """Raw landmarks for the frames of the sign: (T, 107, 3) float32, plus video width and height."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        start = max(int(frame_start), 1)                 # WLASL frames count from 1
        end = int(frame_end) if int(frame_end) > 0 else 10**9
        frames, index = [], 0
        self._open()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index < start:
                    continue
                if index > end:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(self._detect(rgb, int(round((index - 1) * 1000.0 / fps))))
        finally:
            self._close()
            cap.release()
        raw = np.stack(frames) if frames else np.zeros((0, N_POINTS, 3), np.float32)
        return raw, width, height


class FakeExtractor(Extractor):
    """For testing the pipeline without MediaPipe models: random but realistic-looking landmarks."""

    def _open(self):
        self._rng = np.random.default_rng(0)
        self._base = self._rng.uniform(0.3, 0.7, size=(N_POINTS, 3)).astype(np.float32)
        self._base[SHOULDER_L, :2], self._base[SHOULDER_R, :2] = (0.65, 0.6), (0.35, 0.6)

    def _close(self):
        pass

    def _detect(self, rgb, timestamp_ms):
        pts = self._base + self._rng.normal(0, 0.01, size=self._base.shape).astype(np.float32)
        for name, p in [("left_hand", 0.3), ("right_hand", 0.1), ("face", 0.05)]:
            if self._rng.random() < p:
                a, b = GROUPS[name]
                pts[a:b] = np.nan
        return pts


# ------------------------------------------------------------- cleaning
def detection_rates(raw):
    """Fraction of frames in which each part was detected."""
    if len(raw) == 0:
        return {f"det_{g}": 0.0 for g in GROUPS}
    return {f"det_{g}": float(np.mean(~np.isnan(raw[:, a, 0]))) for g, (a, b) in GROUPS.items()}


def to_pixels(raw, width, height):
    """MediaPipe gives x / width and y / height; convert to pixel units so x and y share one scale."""
    px = raw.astype(np.float32).copy()
    px[..., 0] *= width
    px[..., 1] *= height
    px[..., 2] *= width                                 # MediaPipe z uses roughly the same scale as x
    return px


def normalise(seq, width, height):
    """Centre on the shoulder midpoint and divide by shoulder width (medians over the clip).
    Using one centre and scale per clip keeps the body's real movement inside the clip."""
    ls, rs = seq[:, SHOULDER_L, :2], seq[:, SHOULDER_R, :2]
    ok = ~np.isnan(ls[:, 0]) & ~np.isnan(rs[:, 0])
    if ok.any():
        centre = np.median((ls[ok] + rs[ok]) / 2, axis=0)
        scale = float(np.median(np.linalg.norm(ls[ok] - rs[ok], axis=1)))
        used_pose = True
    else:                                               # no shoulders found: fall back to image centre
        centre = np.array([width / 2, height / 2], np.float32)
        scale, used_pose = 0.0, False
    if scale < 1e-3:
        scale, used_pose = width / 4, False
    out = seq.copy()
    out[..., 0] = (out[..., 0] - centre[0]) / scale
    out[..., 1] = (out[..., 1] - centre[1]) / scale
    out[..., 2] = out[..., 2] / scale
    return out, used_pose


def fill_missing(seq):
    """Fill frames where a part was not detected by linear interpolation in time
    (nearest value at the start and end). A part never detected in the clip becomes 0."""
    out = seq.copy()
    t = np.arange(len(seq))
    for a, b in GROUPS.values():
        present = ~np.isnan(seq[:, a, 0])
        if present.all():
            continue
        if not present.any():
            out[:, a:b] = 0.0
            continue
        block = seq[:, a:b].reshape(len(seq), -1)
        filled = np.stack([np.interp(t, t[present], block[present, j]) for j in range(block.shape[1])], axis=1)
        out[:, a:b] = filled.reshape(len(seq), b - a, 3)
    return np.nan_to_num(out, nan=0.0)


def resample(seq, n_frames=N_FRAMES):
    """Stretch or squeeze the clip to exactly n_frames by linear interpolation in time."""
    flat = seq.reshape(len(seq), -1)
    if len(flat) == 1:
        return np.repeat(flat, n_frames, axis=0)
    t_old = np.arange(len(flat))
    t_new = np.linspace(0, len(flat) - 1, n_frames)
    return np.stack([np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])], axis=1)


def clean(raw, width, height):
    """Raw landmarks -> cleaned (T, 107, 3) in shoulder units, plus (T, 2) hand-present flags.
    Hands found in fewer than MIN_HAND_RATE of the frames are treated as false detections and dropped,
    so a wrong detection in one frame is not copied across the whole clip by gap filling."""
    seq = to_pixels(raw, width, height)
    for name in ("left_hand", "right_hand"):
        a, b = GROUPS[name]
        if np.mean(~np.isnan(seq[:, a, 0])) < MIN_HAND_RATE:
            seq[:, a:b] = np.nan
    presence = np.stack([~np.isnan(seq[:, GROUPS[g][0], 0]) for g in ("left_hand", "right_hand")],
                        axis=1).astype(np.float32)
    seq, used_pose = normalise(seq, width, height)
    return fill_missing(seq), presence, used_pose


def process(raw, width, height, n_frames=N_FRAMES):
    """Raw landmarks (T, 107, 3) -> model input (n_frames, 323) float32."""
    if len(raw) == 0:
        raise ValueError("no frames")
    seq, presence, used_pose = clean(raw, width, height)
    flat = np.concatenate([seq.reshape(len(seq), -1), presence], axis=1)
    return resample(flat, n_frames).astype(np.float32), used_pose


# ------------------------------------------------------ parallel running
_EXTRACTOR = None


def _init_worker(model_paths):
    global _EXTRACTOR
    cv2.setNumThreads(1)                                # one video per CPU core
    _EXTRACTOR = FakeExtractor(None) if model_paths is None else Extractor(model_paths)


def _extract_one(task):
    """task = (video_id, absolute video path, frame_start, frame_end, cache_dir)."""
    video_id, path, fs, fe, cache_dir = task
    cache = os.path.join(cache_dir, f"{video_id}.npz")
    if os.path.exists(cache):                           # already done (resume after a restart)
        with np.load(cache) as d:
            raw, width, height, seconds = d["raw"], int(d["width"]), int(d["height"]), float(d["seconds"])
        return {"video_id": video_id, "status": "ok", "n_frames_raw": len(raw), "width": width,
                "height": height, "seconds": seconds, **detection_rates(raw)}
    t0 = time.time()
    try:
        raw, width, height = _EXTRACTOR.extract(path, fs, fe)
        if len(raw) == 0:
            raise ValueError("no frames in the sign range")
        seconds = time.time() - t0
        np.savez(cache, raw=raw, width=width, height=height, seconds=seconds)
        return {"video_id": video_id, "status": "ok", "n_frames_raw": len(raw), "width": width,
                "height": height, "seconds": round(seconds, 2), **detection_rates(raw)}
    except Exception as e:                              # one bad video must not stop the whole run
        return {"video_id": video_id, "status": f"error: {e}", "n_frames_raw": 0,
                "seconds": round(time.time() - t0, 2)}


def run_extraction(tasks, model_paths, cache_dir, workers=None, progress=True):
    """Extract all videos in parallel. model_paths=None uses FakeExtractor (testing only)."""
    import multiprocessing as mpc
    os.makedirs(cache_dir, exist_ok=True)
    workers = workers or os.cpu_count() or 1
    tasks = [(*t, cache_dir) for t in tasks]
    results = []
    ctx = mpc.get_context("spawn")                      # safest with MediaPipe
    with ctx.Pool(workers, initializer=_init_worker, initargs=(model_paths,)) as pool:
        iterator = pool.imap_unordered(_extract_one, tasks, chunksize=1)
        if progress:
            try:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, total=len(tasks), desc="videos")
            except ImportError:
                pass
        for r in iterator:
            results.append(r)
    return results


def pack(video_ids, cache_dir, out_dir):
    """Combine the per-video cache into a few files (Kaggle limits the number of output files):
       landmarks_64.npy (N, 64, 323), raw_landmarks.npz (one array per video), feature_spec.json."""
    os.makedirs(out_dir, exist_ok=True)
    X = np.zeros((len(video_ids), N_FRAMES, N_INPUT), np.float32)
    used_pose, raws = [], {}
    for i, vid in enumerate(video_ids):
        with np.load(os.path.join(cache_dir, f"{vid}.npz")) as d:
            raw, width, height = d["raw"], int(d["width"]), int(d["height"])
        X[i], up = process(raw, width, height)
        used_pose.append(up)
        raws[vid] = raw
    np.save(os.path.join(out_dir, "landmarks_64.npy"), X)
    np.savez_compressed(os.path.join(out_dir, "raw_landmarks.npz"), **raws)
    with open(os.path.join(out_dir, "feature_spec.json"), "w") as f:
        json.dump(feature_spec(), f, indent=1)
    return X, np.array(used_pose)


def draw_points(frame_bgr, pts_xy, colour=(0, 255, 0)):
    """Draw normalised (0-1) landmark points on a BGR frame, for visual checks."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    for x, y in pts_xy:
        if not np.isnan(x):
            cv2.circle(out, (int(x * w), int(y * h)), 2, colour, -1)
    return out
