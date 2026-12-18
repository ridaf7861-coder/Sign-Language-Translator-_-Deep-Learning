"""
WLASL: signer-independent split + open-set (unknown-sign) evaluation helpers.

Usage (Kaggle / Colab):
    python splits_and_openset.py --json /kaggle/input/wlasl-processed/WLASL_v0.3.json \
        --videos /kaggle/input/wlasl-processed/videos --out splits.csv

Part 1 builds the splits. Part 2 holds the functions you call after training
to pick the unknown threshold and report the metrics.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, f1_score

# ---------------------------------------------------------------- Part 1: splits
N_KNOWN = 100            # WLASL100 = known vocabulary
UNK_VAL = range(100, 200)  # glosses 101-200: unknown, used ONLY to pick the threshold
UNK_TEST = range(200, 300) # glosses 201-300: unknown, never seen until the final test
SEED = 42


def load_instances(json_path, video_dir):
    """One row per video that actually exists on disk."""
    with open(json_path) as f:
        data = json.load(f)  # list ordered by gloss frequency
    rows = []
    for gloss_idx, entry in enumerate(data[:300]):
        for inst in entry["instances"]:
            path = os.path.join(video_dir, f"{inst['video_id']}.mp4")
            if not os.path.exists(path):
                continue  # many original WLASL links are dead
            rows.append({
                "video_id": inst["video_id"],
                "path": path,
                "gloss": entry["gloss"],
                "gloss_idx": gloss_idx,
                "signer_id": inst["signer_id"],
                "official_split": inst["split"],
                "frame_start": inst["frame_start"],
                "frame_end": inst["frame_end"],  # -1 = until the end of the video
            })
    return pd.DataFrame(rows)


def signer_independent_split(df, test_frac=0.15, val_frac=0.15):
    """No signer appears in more than one of train / val / test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=SEED)
    trval_idx, test_idx = next(gss.split(df, groups=df["signer_id"]))
    trval = df.iloc[trval_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=SEED)
    tr_idx, val_idx = next(gss2.split(trval, groups=trval["signer_id"]))
    split = pd.Series("test", index=df.index)
    split.iloc[trval_idx[tr_idx]] = "train"
    split.iloc[trval_idx[val_idx]] = "val"
    return split


def build_splits(df):
    df = df.copy()
    df["role"] = np.select(
        [df.gloss_idx < N_KNOWN, df.gloss_idx.isin(UNK_VAL), df.gloss_idx.isin(UNK_TEST)],
        ["known", "unknown_val", "unknown_test"])
    df["si_split"] = signer_independent_split(df)

    # Unknown glosses are never trained on.
    df.loc[df.role == "unknown_val", "si_split"] = df.loc[df.role == "unknown_val", "si_split"].replace({"train": "val", "test": "val"})
    df.loc[df.role == "unknown_test", "si_split"] = "test"

    # Sanity checks
    sig = {s: set(df[(df.si_split == s) & (df.role == "known")].signer_id) for s in ["train", "val", "test"]}
    assert not (sig["train"] & sig["test"]), "signer leak between train and test"
    missing = set(range(N_KNOWN)) - set(df[(df.si_split == "train") & (df.role == "known")].gloss_idx)
    if missing:
        print(f"Warning: {len(missing)} known glosses have no training video; try another SEED")
    return df


# ------------------------------------------------- Part 2: open-set evaluation
def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def known_score(logits, method="energy", T=1.0):
    """Higher score = more likely a KNOWN sign."""
    if method == "msp":      # max softmax probability (simple baseline)
        return softmax(logits, T).max(axis=1)
    if method == "maxlogit":
        return logits.max(axis=1)
    if method == "energy":   # usually better than MSP
        return T * np.log(np.exp((logits - logits.max(1, keepdims=True)) / T).sum(1)) + logits.max(1)
    raise ValueError(method)


def pick_threshold(scores_known_val, target_tpr=0.95):
    """Threshold that keeps `target_tpr` of KNOWN val signs accepted."""
    return np.quantile(scores_known_val, 1 - target_tpr)


def evaluate(logits_known, y_known, logits_unknown, tau, method="energy"):
    """Report closed-set and open-set results separately."""
    pred = logits_known.argmax(1)
    s_k = known_score(logits_known, method)
    s_u = known_score(logits_unknown, method)

    accepted = s_k >= tau
    res = {
        # 1) Known-word recognition (closed set, no rejection)
        "known_top1": (pred == y_known).mean(),
        "known_top5": np.mean([y in np.argsort(-l)[:5] for l, y in zip(logits_known, y_known)]),
        "known_macroF1": f1_score(y_known, pred, average="macro"),
        # 2) Unknown-word rejection
        "unknown_rejection_rate": (s_u < tau).mean(),
        "AUROC_known_vs_unknown": roc_auc_score(
            np.r_[np.ones_like(s_k), np.zeros_like(s_u)], np.r_[s_k, s_u]),
        "FPR_at_95TPR": (s_u >= np.quantile(s_k, 0.05)).mean(),
        # 3) The two together, as the app behaves
        "known_acceptance_rate": accepted.mean(),
        "known_correct_and_accepted": ((pred == y_known) & accepted).mean(),
    }
    return {k: round(float(v), 4) for k, v in res.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", default="splits.csv")
    a = ap.parse_args()

    df = build_splits(load_instances(a.json, a.videos))
    df.to_csv(a.out, index=False)
    print(df.groupby(["role", "si_split"]).agg(videos=("video_id", "size"),
                                                signers=("signer_id", "nunique"),
                                                glosses=("gloss", "nunique")))
