"""
evaluate.py
===========
Phase 5 - model selection on VALIDATION data (the test set never influences the choice).
Phase 6 - unknown-sign score comparison and threshold.
Phase 7 - final test metrics, requirement checks, confusion analysis.

The basic metrics (top-1, top-5, macro-F1, energy score, open-set metrics) are defined in model.py.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from model import classification_metrics, energy_score, open_set_metrics  # noqa: F401  (re-exported)

# Requirements fixed BEFORE any experiment (proposal / CCP report, Table 2)
THRESHOLDS = {
    "R1_macroF1_gain_over_RF": 0.05,
    "R2_cpu_ms_per_clip": 50.0,
    "R3_max_params": 1_000_000,
    "R4_max_train_val_gap": 0.15,
    "R5_min_rejection": 0.80,
    "R5_known_acceptance": 0.95,
}
TIE_MARGIN = 0.02


def select_model(table):
    """Selection rule fixed before the experiments, applied to VALIDATION macro-F1:
    among models meeting R2 (speed) and R3 (size), take the highest val_macro_f1;
    if others are within TIE_MARGIN of it, take the one with fewest parameters.
    `table` has one row per model with columns cpu_ms_per_clip, params, val_macro_f1."""
    t = table.copy()
    t["R2_speed"] = t["cpu_ms_per_clip"] <= THRESHOLDS["R2_cpu_ms_per_clip"]
    t["R3_size"] = t["params"] <= THRESHOLDS["R3_max_params"]
    eligible = t[t["R2_speed"] & t["R3_size"]]
    note = "highest validation macro-F1 among models meeting R2 and R3"
    if eligible.empty:
        eligible, note = t, "no model met R2 and R3; highest validation macro-F1 overall"
    best = eligible["val_macro_f1"].idxmax()
    close = eligible[eligible["val_macro_f1"] >= eligible.loc[best, "val_macro_f1"] - TIE_MARGIN]
    chosen = close["params"].astype(float).idxmin()
    if chosen != best:
        note += f"; {chosen} is within {TIE_MARGIN * 100:.0f} points of {best} and smaller"
    return chosen, note, t


def score(logits, method):
    """Known-sign confidence: energy (default), maximum softmax probability, or maximum logit."""
    if method == "energy":
        return energy_score(logits)
    if method == "msp":
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return p.max(axis=1)
    if method == "maxlogit":
        return logits.max(axis=1)
    raise ValueError(method)


def compare_scores(logits_known, logits_unknown, methods=("energy", "msp", "maxlogit")):
    """AUROC of each score for separating known from unknown signs (validation data only)."""
    rows = []
    for m in methods:
        s_k, s_u = score(logits_known, m), score(logits_unknown, m)
        auroc = roc_auc_score(np.r_[np.ones_like(s_k), np.zeros_like(s_u)], np.r_[s_k, s_u])
        tau = np.quantile(s_k, 1 - THRESHOLDS["R5_known_acceptance"])
        rows.append({"method": m, "AUROC": float(auroc), "rejection_at_95_accept": float((s_u < tau).mean())})
    return pd.DataFrame(rows).set_index("method")


def threshold(logits_known_val, method="energy", acceptance=THRESHOLDS["R5_known_acceptance"]):
    """Threshold that keeps `acceptance` of known validation signs accepted."""
    return float(np.quantile(score(logits_known_val, method), 1 - acceptance))


def confused_pairs(y_true, y_pred, names, top=10):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(names)))
    pairs = [(names.iloc[t], names.iloc[p], int(cm[t, p]))
             for t in range(len(names)) for p in range(len(names)) if t != p and cm[t, p] > 0]
    df = pd.DataFrame(pairs, columns=["true_word", "predicted_as", "count"])
    return cm, df.sort_values("count", ascending=False).head(top).reset_index(drop=True)


def requirements_check(row, rf_test_macro_f1, open_set_row=None):
    """Met / not met for R1-R5 for one model's final (test) results."""
    out = {
        "R1_accuracy": row["test_macro_f1"] >= rf_test_macro_f1 + THRESHOLDS["R1_macroF1_gain_over_RF"],
        "R2_speed": row["cpu_ms_per_clip"] <= THRESHOLDS["R2_cpu_ms_per_clip"],
        "R3_size": row["params"] <= THRESHOLDS["R3_max_params"],
        "R4_overfitting": row["train_val_gap"] <= THRESHOLDS["R4_max_train_val_gap"],
    }
    if open_set_row is not None:
        out["R5_unknown_rejection"] = open_set_row["unknown_rejection_rate"] >= THRESHOLDS["R5_min_rejection"]
    return out
