# Real-Time Sign Language Recognition Using Deep Learning and Open-Set Recognition


A real-time web application that recognises **American Sign Language (ASL) words** from a webcam,
converts them to **text and speech**, and shows **"Unknown Sign"** when it sees a sign it was never
trained on. An optional speech-to-sign mode plays the matching ASL video.

> **Status:** Week 1 – Proposal and project setup. Results will be added as each phase is completed.

---

## Features

| # | Feature | Status |
|---|---------|--------|
| 1 | Recognise isolated ASL words from webcam video | Planned |
| 2 | Track hands, face and upper body with MediaPipe Holistic | Planned |
| 3 | Convert recognised signs into text | Planned |
| 4 | Detect unfamiliar signs and display "Unknown Sign" (open-set recognition) | Planned |
| 5 | Convert recognised words into speech | Planned |
| 6 | Optional speech-to-sign using WLASL videos | Planned |
| 7 | Real-time web app on Hugging Face Spaces | Planned |

---

## Problem

Deaf and speech-impaired people rely on ASL, which most hearing people cannot understand.
Recent sign language translators (2024–2026):

- mostly recognise static letters or small custom vocabularies,
- are tested only on signers seen during training,
- always output a known word, even for a sign they were never taught,
- lose much of their accuracy on new signers, cameras or in real time.

This project builds a word-level ASL recogniser that is evaluated on **unseen signers** and can
**reject unknown signs** instead of guessing.

---

## Objectives

1. Build a MediaPipe + Random Forest baseline on WLASL100 and report top-1, top-5 accuracy and
   macro-F1 on the official split and a signer-independent split.
2. Train a BiLSTM / Transformer that improves signer-independent macro-F1 by at least 5% over the
   baseline, and rejects at least 80% of unknown signs while accepting 95% of known signs.
3. Deploy a real-time web app that shows each sign as text and speech (or "Unknown Sign")
   in under 1 second per sign.

---

## Dataset

**WLASL – Word-Level American Sign Language** (Li et al., WACV 2020)
Kaggle copy used in this project: <https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed>

| Vocabulary | Words | Used for |
|------------|-------|----------|
| Known | 1–100 (WLASL100) | Training, validation and testing |
| Unknown-validation | 101–200 | Choosing the unknown-sign threshold only |
| Unknown-test | 201–300 | Final unknown-sign test only (never seen before) |

- About 12,000 videos (~5 GB) with JSON metadata: word, signer ID, frame range, official split.
- Licence: WLASL terms – research and academic use only.
- Missing videos and removed words are documented in `docs/project_notes.md`.

### Where the data lives

The dataset is **not stored in this repository**.

| Item | Location |
|------|----------|
| Original WLASL videos | Kaggle input: `+ Add Input` → `wlasl-processed` |
| Extracted landmarks (`.npy`) | Saved as a private Kaggle Dataset |
| Trained models and results | Kaggle notebook outputs / Kaggle Dataset |
| Code, small files, docs | This GitHub repository |
| Final small model + app | Hugging Face Spaces |

---

## Method

```
WLASL videos (Kaggle)
   → MediaPipe Holistic landmarks (hands, upper body, ~40 face points)
   → normalise to shoulders, resample to 64 frames
   → Random Forest baseline  |  BiLSTM / Transformer
   → energy-score threshold τ  →  known word  or  "Unknown Sign"
   → text, speech, transcript
```

**Live app pipeline:** webcam → MediaPipe → 64-frame rolling buffer → motion gate →
prediction every 8 frames → smoothing → threshold check → word or "Unknown Sign".

---

## Evaluation

| What | Metrics |
|------|---------|
| Known words | Top-1, top-5, macro-F1, confusion matrix, most-confused word pairs |
| Unknown words | Rejection rate, AUROC, FPR at 95% TPR |
| Combined | Known signs accepted; known signs correct **and** accepted |
| App | Latency (ms per sign) |

Official and signer-independent results are reported **separately**.

### Research rules

1. Test data is never used for training or model selection.
2. Hyperparameters and the threshold τ are chosen on validation data only.
3. Splits are frozen in `splits.csv` once created.
4. No signer appears in both training and testing (signer-independent split).
5. Every experiment is recorded so it can be reproduced.
6. No accuracy figure is reported unless it comes from an actual run.

---

## Tech stack

| Tool | Why |
|------|-----|
| Kaggle Notebooks (GPU) | Dataset stays online; free GPU; no laptop storage needed |
| OpenCV | Read video frames and webcam input |
| MediaPipe Holistic | Fast hand, face and pose landmarks |
| NumPy, Pandas | Landmark arrays, metadata and result tables |
| scikit-learn | Random Forest baseline, metrics, signer-grouped splits |
| PyTorch (or TensorFlow) | BiLSTM and Transformer models |
| Matplotlib, Seaborn | Graphs and confusion matrices |
| Gradio / Streamlit | Web app interface |
| Hugging Face Spaces | Free app hosting |
| GitHub | Code and documentation |

---

## Repository structure

```
sign-language-recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_explore.ipynb            # Dataset exploration (Week 2)
│   ├── 02_extract_landmarks.ipynb  # MediaPipe landmark extraction
│   ├── 03_baseline_rf.ipynb        # Random Forest baseline
│   ├── 04_train_lstm.ipynb         # BiLSTM model
│   ├── 05_train_transformer.ipynb  # Transformer model
│   ├── 06_open_set.ipynb           # Unknown-sign threshold
│   └── 07_evaluate.ipynb           # Final test-set evaluation
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── splits_and_openset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── data/                           # Notes + small files only (dataset stays on Kaggle)
├── models/                         # Small final model files only
├── app/
│   ├── app.py
│   └── utils.py
├── results/
│   ├── figures/
│   └── tables/
├── reports/                        # Proposal, literature table, final report
└── docs/
    └── project_notes.md
```

Notebooks are developed and run on **Kaggle**, then downloaded (`File → Download notebook`)
and committed here.

---

## Roadmap

| Week | Phase | Output | Status |
|------|-------|--------|--------|
| 1 | Proposal, literature table, GitHub repo, Kaggle setup | Proposal + repo | In progress |
| 2 | Data exploration, frozen splits, landmark extraction, Random Forest baseline | Notebooks + baseline results | Planned |
| 3 | BiLSTM / Transformer, ablations, unknown-sign threshold, final evaluation | Results, graphs, saved model | Planned |
| 4 | Live app, deployment, report, slides, demo video | Live app + report | Planned |

---

## How to run

**Notebooks (Kaggle):**

1. Open a notebook from `notebooks/` on Kaggle (`File → Import Notebook`).
2. Click **+ Add Input**, search **wlasl-processed**, and add it.
3. Turn on the GPU (`Settings → Accelerator → GPU`) for training notebooks.
4. Run all cells.

**Local setup (code editing only):**

```bash
git clone https://github.com/ridaf7861-coder/Sign-Language-Translator-_-Deep-Learning.git
cd Sign-Language-Translator-_-Deep-Learning
pip install -r requirements.txt
```

**App:** instructions will be added in Week 4. Live demo link: _coming soon_.

---

## Results

_To be added after Week 2 (baseline) and Week 3 (deep models and unknown-sign detection)._

---

## Team

| Name | Roll number | GitHub | Role |
|------|-------------|--------|------|
| Eman Muzammil | f2024cs038 | Eman-Muzammil | |
| Rida Fatima | f2024cs045 | ridaf7861-coder | |
| Hamna Aftab | f2024cs033 | hamnaaftabch-ctrl | |
| Fatima Khan | f2024cs010 | fatimakhan_221 | |

---

## References

The full list of 18 papers (2024–2026) and the literature table are in `docs/` and the project proposal.
Main dataset reference:

D. Li, C. Rodriguez, X. Yu, and H. Li, "Word-level deep sign language recognition from video:
A new large-scale dataset and methods comparison," in *Proc. IEEE WACV*, 2020, pp. 1459–1469.
