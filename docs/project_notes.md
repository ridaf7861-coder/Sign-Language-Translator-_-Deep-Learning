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

- splits.csv created on: 21 Dec 2026 (02_make_splits.ipynb, Kaggle)
- Random seed: 42 (300 candidate signer partitions, best = trial 27)
- Fingerprint (MD5): 5b4409e11c830b49fd20adcfa1fbc966
- Rows: 2,660 (known 1,013 · unknown-val 858 · unknown-test 789)
- SI split (known): train 734 / 44 signers, val 141 / 9 signers / 70 words,
  test 138 / 11 signers / 87 words. No signer shared; all 100 words in train.
- Official split (known): train 748, val 165 (89 words), test 100 (72 words).
- SI unknown-val: 724 used, 134 unused (recorded by SI test signers).
- Decision: kept trial 27 by the pre-set rule; did not switch to trial 42
  (better coverage, but 4.5% less training data, and the rule was fixed in advance).
- Limitation: SI val covers 70/100 words from 9 signers.:

## 4. Experiment log (Phases 4–7)

| Date | Notebook | Model | Split | Main settings | Top-1 | Macro-F1 | Notes |
|------|----------|-------|-------|---------------|-------|----------|-------|
| | | | | | | | |

Rule: only write numbers that come from an actual run.
