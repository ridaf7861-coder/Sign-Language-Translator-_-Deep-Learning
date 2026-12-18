"""
preprocessing.py – MediaPipe Holistic landmark extraction and normalisation.

Filled in during Phase 3:
  - extract hands (21 points each), upper-body pose, ~40 face points (x, y, z)
  - fill missing landmarks
  - normalise to the shoulders
  - resample every clip to 64 frames
"""

N_FRAMES = 64


def extract_landmarks(video_path, frame_start, frame_end):
    """Phase 3: return an array of shape (frames, features) for one video."""
    raise NotImplementedError("Implemented in Phase 3")
