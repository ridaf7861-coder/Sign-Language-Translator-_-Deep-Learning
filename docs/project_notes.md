# Project notes

A running log of decisions and experiments, so every result can be reproduced.
Add a new entry every time something is decided or a model is trained.

---

## 1. Dataset facts (filled in Phase 1)

| Item | Value |
|------|-------|
| Kaggle dataset path |/kaggle/input/datasets/risangbaskoro/wlasl-processed |
| JSON metadata file |WLASL_v0.3.json |
| Video folder |videos/ |
| Total words in JSON |2,000 |
| Total video entries in JSON |21,083 |
| Videos actually available |11,980 |
| Videos missing |9,103 (43.2%), matches missing.txt exactly |
| Unique signers |119 in total, 78 with available videos |

## 2. Vocabulary decisions (filled in Phase 1)

| Group | Words | Videos | Notes |
|-------|-------|--------|-------|
| Known (WLASL100) | | | |
| Unknown-validation (101–200) | | | |
| Unknown-test (201–300) | | | |

Words removed and why:

-

## 3. Splits (filled in Phase 2)

- `splits.csv` created on: 
- Random seed: 
- Notes:

## 4. Experiment log (Phases 4–7)

| Date | Notebook | Model | Split | Main settings | Top-1 | Macro-F1 | Notes |
|------|----------|-------|-------|---------------|-------|----------|-------|
| | | | | | | | |

Rule: only write numbers that come from an actual run.
