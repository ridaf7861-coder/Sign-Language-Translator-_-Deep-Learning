"""
data_loader.py
==============
Finds the outputs of earlier phases among the Kaggle inputs, loads the landmark arrays,
and builds the train / validation / test sets of each protocol.

Feature layout per frame (see feature_spec.json from Phase 3):
    columns   0-62   left hand   (21 points x, y, z)
    columns  63-125  right hand
    columns 126-200  upper-body pose (25 points)
    columns 201-320  face (40 points)
    columns 321-322  left / right "hand present" flags
"""
import glob
import json
import os

import numpy as np
import pandas as pd

FACE_COLS = slice(201, 321)
N_COORD = 321


def find_file(name, extra_dirs=()):
    """Path of the first file called `name` in the Kaggle inputs (or extra folders)."""
    for root in list(extra_dirs) + ["/kaggle/input", "/kaggle/working"]:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError(f"{name} not found. Attach the notebook that produces it with + Add Input.")


def load_landmarks(extra_dirs=()):
    """Phase 3 output: X (N, 64, 323) and the index table (one row per video, same order)."""
    x_path = find_file("landmarks_64.npy", extra_dirs)
    folder = os.path.dirname(x_path)
    X = np.load(x_path)
    index = pd.read_csv(os.path.join(folder, "landmarks_index.csv"), dtype={"video_id": str})
    if len(index) != len(X) or not (index["row"].to_numpy() == np.arange(len(index))).all():
        raise ValueError("landmarks_64.npy and landmarks_index.csv do not match.")
    if not np.isfinite(X).all():
        raise ValueError("landmarks contain NaN or infinite values.")
    return X, index, folder


def get_protocol(X, index, protocol):
    """Known-word train / val / test arrays for 'si' (signer-independent) or 'official'."""
    col = {"si": "si_split", "official": "official_split"}[protocol]
    known = index[index["role"] == "known"]
    parts = {}
    for split in ("train", "val", "test"):
        rows = known[known[col] == split]
        parts[split] = (X[rows["row"].to_numpy()], rows["label"].to_numpy(), rows["video_id"].to_numpy())
    return parts


def unknown_sets(X, index):
    """Unknown-word videos for open-set work (never used for training)."""
    def take(mask):
        return X[index.loc[mask, "row"].to_numpy()]
    return {
        "unknown_val": take((index["role"] == "unknown_val") & (index["si_split"] == "val")),
        "unknown_test_all": take(index["role"] == "unknown_test"),
        "unknown_test_new_signers": take((index["role"] == "unknown_test") & (index["si_signer_group"] != "train")),
    }


def gloss_names(index):
    known = index[index["role"] == "known"]
    return known.drop_duplicates("label").set_index("label")["gloss"].sort_index()


# ------------------------------------------------- feature variants (ablations)
def add_velocity(X):
    """Append frame-to-frame differences of the landmark coordinates (first frame: zeros)."""
    v = np.diff(X[..., :N_COORD], axis=1, prepend=X[:, :1, :N_COORD])
    return np.concatenate([X, v], axis=-1).astype(np.float32)


def drop_face(X):
    """Remove the 40 face points (120 columns)."""
    keep = np.r_[0:FACE_COLS.start, FACE_COLS.stop:X.shape[-1]]
    return X[..., keep]


FEATURE_VARIANTS = {"base": lambda X: X, "no_face": drop_face, "velocity": add_velocity}


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)
