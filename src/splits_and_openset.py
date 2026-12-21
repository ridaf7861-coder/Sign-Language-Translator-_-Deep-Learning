"""
splits_and_openset.py
=====================
Phase 2  - builds the frozen data splits for WLASL (official + signer-independent).
Phase 6/7 - helper functions for unknown-sign (open-set) evaluation.

Vocabulary (decided in Phase 1, 01_explore.ipynb):
    words 1-100   -> known          (WLASL100, the classes the model learns)
    words 101-200 -> unknown_val    (only used to choose the unknown-sign threshold)
    words 201-300 -> unknown_test   (only used once, in the final test)
A known word is kept if it has >= MIN_VIDEOS available videos and >= MIN_SIGNERS signers.

Two protocols are stored side by side in splits.csv:
    official_split : the train/val/test labels that come with WLASL
                     (signers overlap between train and test).
    si_split       : signer-independent - no signer appears in more than one of
                     train / val / test for the known words.

Leakage rules enforced here:
    * unknown words never appear in any training split;
    * in the signer-independent protocol, unknown-val videos recorded by TEST
      signers are not used (si_split = "unused"), so the threshold is never
      tuned on people who appear in the test set.
"""
import hashlib
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# ----------------------------------------------------------------- settings
SEED = 42
N_KNOWN = 100            # words 1-100
UNK_VAL_END = 200        # words 101-200
UNK_TEST_END = 300       # words 201-300
MIN_VIDEOS = 5           # Phase 1 rule for keeping a known word
MIN_SIGNERS = 3          # Phase 1 rule for keeping a known word

SI_TEST_FOLDS = 7        # 1/7 of known videos (about 14%) go to test
SI_VAL_FOLDS = 6         # 1/6 of the rest (about 14% of all) go to val
SI_TARGET = {"train": 0.72, "val": 0.14, "test": 0.14}
N_TRIALS = 300           # how many candidate signer partitions to compare
MIN_TRAIN_PER_WORD = 2   # every known word must keep at least this many training videos

DATASET_CANDIDATES = [
    "/kaggle/input/datasets/risangbaskoro/wlasl-processed",
    "/kaggle/input/wlasl-processed",
]


# ------------------------------------------------------- Phase 2: loading
def find_data_dir(candidates=DATASET_CANDIDATES):
    """Return the first folder that exists (or the WLASL_DIR environment variable)."""
    path = os.environ.get("WLASL_DIR") or next((p for p in candidates if os.path.isdir(p)), None)
    if path is None:
        raise FileNotFoundError("WLASL not found. Attach 'wlasl-processed' with + Add Input.")
    return path


def load_metadata(data_dir):
    """One row per video listed in WLASL_v0.3.json, with an 'available' flag."""
    with open(os.path.join(data_dir, "WLASL_v0.3.json")) as f:
        data = json.load(f)
    video_dir = os.path.join(data_dir, "videos")
    on_disk = {os.path.splitext(n)[0] for n in os.listdir(video_dir) if n.endswith(".mp4")}

    rows = []
    for rank, entry in enumerate(data, start=1):          # rank 1 = most frequent word
        for inst in entry["instances"]:
            vid = str(inst["video_id"])
            rows.append({
                "video_id": vid,
                "video_path": f"videos/{vid}.mp4",          # relative to the dataset folder
                "gloss": entry["gloss"],
                "gloss_rank": rank,
                "signer_id": int(inst["signer_id"]),
                "official_json_split": inst["split"],
                "frame_start": int(inst["frame_start"]),
                "frame_end": int(inst["frame_end"]),        # -1 = until the end of the video
                "available": vid in on_disk,
            })
    meta = pd.DataFrame(rows)
    meta["role"] = pd.cut(meta["gloss_rank"], [0, N_KNOWN, UNK_VAL_END, UNK_TEST_END, 10**9],
                          labels=["known", "unknown_val", "unknown_test", "not_used"]).astype(str)
    return meta


def apply_vocabulary(meta):
    """Keep available videos of words 1-300 that pass the Phase 1 rules."""
    df = meta[meta["available"] & (meta["role"] != "not_used")].copy()
    stats = df.groupby("gloss_rank").agg(n_videos=("video_id", "size"),
                                         n_signers=("signer_id", "nunique"))
    df = df.join(stats, on="gloss_rank")
    is_known = df["role"] == "known"
    keep = np.where(is_known,
                    (df["n_videos"] >= MIN_VIDEOS) & (df["n_signers"] >= MIN_SIGNERS),
                    df["n_videos"] >= 1)
    removed = sorted(df.loc[~keep, "gloss"].unique())
    df = df[keep].drop(columns=["n_videos", "n_signers"])
    if df["video_id"].duplicated().any():
        raise ValueError("Duplicate video_id found in the metadata.")
    return df.reset_index(drop=True), removed


def add_labels(df):
    """Class index 0..K-1 for known words (by frequency rank); -1 for unknown words."""
    known_glosses = (df.loc[df["role"] == "known", ["gloss_rank", "gloss"]]
                       .drop_duplicates().sort_values("gloss_rank")["gloss"].tolist())
    label_map = {g: i for i, g in enumerate(known_glosses)}
    df = df.copy()
    df["label"] = df["gloss"].map(label_map).fillna(-1).astype(int)
    return df, label_map


# ------------------------------------------------ Phase 2: the two protocols
def add_official_split(df):
    """Official protocol: known words keep WLASL's own split; unknown words never train."""
    df = df.copy()
    df["official_split"] = np.select(
        [df["role"] == "known", df["role"] == "unknown_val", df["role"] == "unknown_test"],
        [df["official_json_split"], "val", "test"])
    return df


def _candidate_partition(known, random_state):
    """One signer-grouped, class-stratified train/val/test partition of the known videos."""
    y, groups = known["label"].to_numpy(), known["signer_id"].to_numpy()
    split = np.full(len(known), "train", dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # some words have fewer videos than folds
        outer = StratifiedGroupKFold(n_splits=SI_TEST_FOLDS, shuffle=True, random_state=random_state)
        trval_idx, test_idx = next(outer.split(known, y, groups))
        inner = StratifiedGroupKFold(n_splits=SI_VAL_FOLDS, shuffle=True, random_state=random_state + 1)
        tr_sub, val_sub = next(inner.split(known.iloc[trval_idx], y[trval_idx], groups[trval_idx]))
    split[test_idx] = "test"
    split[trval_idx[val_sub]] = "val"
    return split


def score_partition(known, split):
    """Quality of a partition. Lower 'penalty' is better; 'words_low_train' must be 0."""
    s = pd.Series(split, index=known.index)
    n_words = known["label"].nunique()
    train_counts = known.loc[s == "train", "label"].value_counts().reindex(range(n_words), fill_value=0)
    frac = s.value_counts(normalize=True).reindex(["train", "val", "test"], fill_value=0)
    test_cov = known.loc[s == "test", "label"].nunique() / n_words
    val_cov = known.loc[s == "val", "label"].nunique() / n_words
    words_low_train = int((train_counts < MIN_TRAIN_PER_WORD).sum())
    size_error = sum(abs(frac[k] - SI_TARGET[k]) for k in SI_TARGET)
    penalty = (1 - test_cov) + 0.5 * (1 - val_cov) + 2 * size_error
    return {"words_low_train": words_low_train, "test_word_coverage": round(test_cov, 3),
            "val_word_coverage": round(val_cov, 3), "train_frac": round(frac["train"], 3),
            "val_frac": round(frac["val"], 3), "test_frac": round(frac["test"], 3),
            "penalty": round(penalty, 4)}


def search_signer_independent(df, n_trials=N_TRIALS, seed=SEED):
    """Try many signer partitions and keep the best one (deterministic for a given seed)."""
    known = df[df["role"] == "known"]
    trials, best_split, best_key = [], None, None
    for t in range(n_trials):
        split = _candidate_partition(known, random_state=seed + 2 * t)
        score = score_partition(known, split)
        score["trial"] = t
        trials.append(score)
        key = (score["words_low_train"], score["penalty"])
        if best_key is None or key < best_key:
            best_key, best_split = key, split
    trials = pd.DataFrame(trials).sort_values(["words_low_train", "penalty"]).reset_index(drop=True)
    if trials.loc[0, "words_low_train"] > 0:
        warnings.warn("No partition gives every known word enough training videos; "
                      "increase N_TRIALS or lower MIN_TRAIN_PER_WORD.")
    return pd.Series(best_split, index=known.index), trials


def add_signer_independent_split(df, known_split):
    """Write si_split for known videos, then place unknown videos without leakage."""
    df = df.copy()
    known = df["role"] == "known"
    df.loc[known, "si_split"] = known_split
    signer_group = df.loc[known].groupby("signer_id")["si_split"].first()
    df["si_signer_group"] = df["signer_id"].map(signer_group).fillna("unseen")

    unk_val = df["role"] == "unknown_val"
    # threshold tuning must not use people who are in the test set
    df.loc[unk_val, "si_split"] = np.where(df.loc[unk_val, "si_signer_group"] == "test", "unused", "val")
    df.loc[df["role"] == "unknown_test", "si_split"] = "test"
    return df


# -------------------------------------------------------- Phase 2: checks
def check_splits(df):
    """Raise an error if any leakage rule is broken. Returns a list of passed checks."""
    passed = []
    known = df[df["role"] == "known"]

    sets = {s: set(known.loc[known["si_split"] == s, "signer_id"]) for s in ["train", "val", "test"]}
    assert not (sets["train"] & sets["val"]), "signer in both SI train and SI val"
    assert not (sets["train"] & sets["test"]), "signer in both SI train and SI test"
    assert not (sets["val"] & sets["test"]), "signer in both SI val and SI test"
    passed.append("No signer is shared between SI train, val and test (known words)")

    unknown = df[df["role"] != "known"]
    assert not (unknown["official_split"] == "train").any(), "unknown word in official train"
    assert not (unknown["si_split"] == "train").any(), "unknown word in SI train"
    passed.append("Unknown words never appear in a training split")

    assert set(df.loc[df["role"] == "known", "gloss"]).isdisjoint(df.loc[df["role"] != "known", "gloss"])
    assert set(df.loc[df["role"] == "unknown_val", "gloss"]).isdisjoint(
        df.loc[df["role"] == "unknown_test", "gloss"])
    passed.append("Known, unknown-val and unknown-test words do not overlap")

    uv = df[(df["role"] == "unknown_val") & (df["si_split"] == "val")]
    assert not uv["signer_id"].isin(sets["test"]).any(), "unknown-val video from an SI test signer"
    passed.append("SI threshold-tuning videos contain no SI test signers")

    n_words = known["label"].nunique()
    for col in ["si_split", "official_split"]:
        tr = known.loc[known[col] == "train", "label"].nunique()
        assert tr == n_words, f"{n_words - tr} known words have no training video in {col}"
    passed.append("Every known word has training videos in both protocols")

    assert not df["video_id"].duplicated().any(), "duplicate video_id"
    assert (df.loc[df["role"] == "known", "label"] >= 0).all()
    assert (df.loc[df["role"] != "known", "label"] == -1).all()
    passed.append("Video IDs are unique and labels are consistent")
    return passed


def summarise(df, split_col):
    """Videos, words and signers per role and split."""
    return (df.groupby(["role", split_col])
              .agg(videos=("video_id", "size"), words=("gloss", "nunique"),
                   signers=("signer_id", "nunique"))
              .reset_index())


# ----------------------------------------------------- Phase 2: freezing
COLUMNS = ["video_id", "video_path", "gloss", "gloss_rank", "label", "role", "signer_id",
           "frame_start", "frame_end", "official_split", "si_split", "si_signer_group"]


def file_md5(path):
    """Fingerprint of a file; if the file changes by one byte, the fingerprint changes."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_splits(df, label_map, removed, trials, out_dir, data_dir):
    """Write splits.csv, label_map.json and split_info.json; return the info dict."""
    os.makedirs(out_dir, exist_ok=True)
    out = df[COLUMNS].sort_values(["gloss_rank", "video_id"]).reset_index(drop=True)
    csv_path = os.path.join(out_dir, "splits.csv")
    out.to_csv(csv_path, index=False)
    with open(os.path.join(out_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=1)
    info = {
        "created_from": data_dir,
        "seed": SEED, "n_trials": N_TRIALS,
        "rules": {"MIN_VIDEOS": MIN_VIDEOS, "MIN_SIGNERS": MIN_SIGNERS,
                  "MIN_TRAIN_PER_WORD": MIN_TRAIN_PER_WORD, "SI_TARGET": SI_TARGET},
        "removed_words": removed,
        "best_partition": trials.iloc[0].to_dict(),
        "rows": len(out),
        "splits_csv_md5": file_md5(csv_path),
    }
    with open(os.path.join(out_dir, "split_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=float)
    return info


def load_frozen_splits(csv_path, expected_md5=None):
    """Use this in every later notebook: loads splits.csv and checks it was not changed."""
    if expected_md5 is not None and file_md5(csv_path) != expected_md5:
        raise ValueError("splits.csv has changed since it was frozen. Do not edit it.")
    return pd.read_csv(csv_path, dtype={"video_id": str})


# ------------------------------------------- Phase 6/7: open-set evaluation
def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def known_score(logits, method="energy", T=1.0):
    """Higher score = more likely a KNOWN sign."""
    if method == "msp":       # maximum softmax probability (simple baseline)
        return softmax(logits, T).max(axis=1)
    if method == "maxlogit":
        return logits.max(axis=1)
    if method == "energy":    # negative free energy, usually better than MSP
        m = logits.max(axis=1, keepdims=True)
        return (T * np.log(np.exp((logits - m) / T).sum(axis=1)) + m[:, 0])
    raise ValueError(method)


def pick_threshold(scores_known_val, target_tpr=0.95):
    """Threshold that keeps `target_tpr` of KNOWN validation signs accepted."""
    return float(np.quantile(scores_known_val, 1 - target_tpr))


def evaluate_open_set(logits_known, y_known, logits_unknown, tau, method="energy"):
    """Known-word accuracy and unknown-word rejection, reported separately."""
    pred = logits_known.argmax(axis=1)
    s_k, s_u = known_score(logits_known, method), known_score(logits_unknown, method)
    accepted = s_k >= tau
    top5 = np.argsort(-logits_known, axis=1)[:, :5]
    res = {
        "known_top1": (pred == y_known).mean(),
        "known_top5": np.mean([y in row for y, row in zip(y_known, top5)]),
        "known_macroF1": f1_score(y_known, pred, average="macro"),
        "unknown_rejection_rate": (s_u < tau).mean(),
        "AUROC_known_vs_unknown": roc_auc_score(
            np.r_[np.ones_like(s_k), np.zeros_like(s_u)], np.r_[s_k, s_u]),
        "FPR_at_95TPR": (s_u >= np.quantile(s_k, 0.05)).mean(),
        "known_acceptance_rate": accepted.mean(),
        "known_correct_and_accepted": ((pred == y_known) & accepted).mean(),
    }
    return {k: round(float(v), 4) for k, v in res.items()}
