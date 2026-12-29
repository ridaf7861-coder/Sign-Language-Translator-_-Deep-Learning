# Real-Time Sign Language Recognition Using Deep Learning and Open-Set Recognition

Deep Learning Lab project · AI335L / CS455L · NASTP Institute of Information Technology (NIIT), Lahore ·
Instructor: M. Haseeb

A web app that recognises **American Sign Language (ASL) words** from a short webcam clip, shows the word as
**text**, reads it out as **speech**, and answers **"Unknown sign"** when the sign does not look like one of
the 100 words it was trained on.

**Live demo:** <https://huggingface.co/spaces/Rida-Bella/Sign_Language_Translator>

> **Status:** Phases 0–8 complete (data, splits, landmarks, baseline, deep models, unknown-sign threshold,
> final test, web app). All numbers below come from actual Kaggle runs.

---

## Features

| # | Feature | Status |
|---|---------|--------|
| 1 | Recognise isolated ASL words (WLASL100) from a webcam clip or uploaded video | Done |
| 2 | Track hands and upper body with MediaPipe (Tasks API) | Done |
| 3 | Show the recognised word as text, with the top-5 words | Done |
| 4 | Answer "Unknown sign" when the energy score is below a threshold τ (open-set recognition) | Done (weak, see results) |
| 5 | Read the result aloud (espeak-ng) | Done |
| 6 | Evaluate on signers never seen in training (signer-independent split) | Done |
| 7 | Web app on Hugging Face Spaces (Gradio) | Done |
| 8 | Continuous live streaming (no record/stop) | Future work |
| 9 | Speech-to-sign | Future work |

---

## Problem
Deaf and speech-impaired people rely on ASL, which most hearing people cannot understand. Recent sign language
translators (2024–2026) mostly recognise letters or small custom vocabularies, are tested on signers seen during
training, and always output a known word, even for a sign they were never taught. This project builds a
word-level ASL recogniser that is **tested on unseen signers** and can **reject unknown signs** instead of guessing.


---

## Dataset

**WLASL – Word-Level American Sign Language** (Li et al., WACV 2020), Kaggle copy:
<https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed>

| Vocabulary | Words | Videos available | Used for |
|------------|-------|------------------|----------|
| Known | 1–100 (WLASL100) | 1,013 | Training, validation and testing |
| Unknown-validation | 101–200 | 858 | Choosing the threshold τ only |
| Unknown-test | 201–300 | 789 | Final unknown-sign test only |

- 21,083 entries in the metadata, 11,980 videos available (43.2% of links are missing); 119 signers (78 with videos).
- 97% of the official test videos come from signers who also appear in training, so we built a second,
  **signer-independent (SI)** split with no shared signers.
- The dataset is **not stored in this repository**. It stays on Kaggle; only code, small files and docs are here.
- Licence: WLASL terms – research and academic use only.

### Splits (frozen in `splits.csv`, MD5-checked)

| Protocol | Train | Validation | Test |
|----------|-------|------------|------|
| Official | 748 videos | 165 videos (89 words) | 100 videos (72 words) |
| Signer-independent | 734 videos, 44 signers | 141 videos, 9 signers (70 words) | 138 videos, 11 signers (87 words) |

---

## Method

```
WLASL video
  → MediaPipe Tasks API: 2 hands (21 points each), upper body (25 points), 40 face points
  → clean: pixel coordinates, shoulder-centred and shoulder-width scaled, gaps filled, resampled to 64 frames
  → 64 frames × 323 numbers (107 points × 3 + 2 hand-present flags)
  → models: Random Forest baseline | ANN | 1D-CNN | BiLSTM | BiGRU (Keras Sequential)
  → selection on VALIDATION macro-F1 (must meet speed R2 and size R3)
  → ablation on validation: removing the face points helps a lot → final model = 1D-CNN without face (203 numbers/frame)
  → energy score ≥ τ (τ set on validation unknown words) → known word, else "Unknown sign"
```

**Requirements fixed before the experiments**

| | Requirement |
|---|---|
| R1 | Signer-independent test macro-F1 at least 5 points above the Random Forest |
| R2 | ≤ 50 ms per clip on CPU (model only) |
| R3 | ≤ 1 million parameters |
| R4 | Train–validation accuracy gap ≤ 15 points |
| R5 | ≥ 80% of unknown signs rejected while accepting about 95% of known signs |

**Research rules:** test data never used for training or selection · τ and all choices made on validation data ·
splits frozen · no signer in both training and testing (SI split) · 3 seeds (42, 7, 123), mean reported ·
no number reported unless it comes from an actual run.

---

## Results

### Model selection (signer-independent validation, mean over 3 seeds)

| Model | Parameters | CPU ms / clip | Val macro-F1 | Train–val gap |
|-------|-----------:|--------------:|-------------:|--------------:|
| ANN | 5,338,084 | 3.1 | 2.9 ± 2.9 | 3.1 |
| **1D-CNN (selected)** | 141,028 | 1.7 | **10.7 ± 3.7** | 48.8 |
| BiLSTM | 640,100 | 19.6 | 4.8 ± 1.7 | 45.8 |
| BiGRU | 484,452 | 16.1 | 9.2 ± 0.4 | 85.9 |

### Ablations on the 1D-CNN (validation, mean ± std over 3 seeds)

| Change | Val macro-F1 | Change |
|--------|-------------:|-------:|
| Selected model (all features) | 10.7 ± 3.7 | – |
| No augmentation | 11.1 ± 4.8 | +0.5 |
| **No face points** | **22.1 ± 1.7** | **+11.5** |
| With velocity features | 13.9 ± 1.9 | +3.2 |

Every no-face seed beat every full-feature seed, so the final model drops the face points. This decision used
validation data only and was made before the test set was opened.

### Final test (test set used once)

**Final model: 1D-CNN without face points** – 102,628 parameters, 1.2 ms per clip on CPU.

| Signer-independent test (138 videos, 87 words) | Final model | Random Forest |
|---|---:|---:|
| Top-1 accuracy | **30.0%** | 22.5% |
| Top-5 accuracy | **62.6%** | 47.8% |
| Macro-F1 | **28.3%** | 18.1% |

**Test macro-F1, official vs signer-independent** (mean over 3 seeds):

| Model | Official (signers seen) | Signer-independent | Drop |
|-------|------------------------:|-------------------:|-----:|
| Random Forest | 19.4 | 18.1 | 1.3 |
| ANN | 8.5 | 1.2 | 7.3 |
| 1D-CNN | 23.1 | 15.4 | 7.7 |
| BiLSTM | 7.5 | 5.5 | 2.0 |
| BiGRU | 19.2 | 12.1 | 7.1 |
| **1D-CNN, no face (final)** | **30.3** | **28.3** | **2.0** |

Removing the face points made the model almost as good on new people as on people it has seen: the face mostly
tells the model *who* is signing, which it memorised instead of the signs.

**Unknown-sign detection** (energy score, τ = 2.093 chosen on validation):

| Unknown set | Unknown rejected | Known accepted | AUROC | FPR@95TPR |
|-------------|-----------------:|---------------:|------:|----------:|
| All unknown-test words (789 videos) | 9.3% | 91.3% | 0.551 | 0.935 |
| Unknown words by new signers (233 videos) | 7.3% | 91.3% | 0.507 | 0.957 |

**Requirements:** R1 met (+10.2 points) · R2 met (1.2 ms) · R3 met (102,628 parameters) ·
R4 not met (gap about 54 points) · R5 not met (unknown detection close to chance).

**Main limits:** about 7 training videos per word causes heavy overfitting; unknown-sign detection does not work
yet; signs made at the same place on the head (e.g. *mother* / *hat*) are often confused because hands are hard
to track in front of the face.

---

## Web app (Phase 8)

Record one sign → MediaPipe hands + body → same cleaning as training → 1D-CNN → top-5 words, or "Unknown sign"
when the energy score is below τ → word read aloud.

- Live: <https://huggingface.co/spaces/Rida-Bella/Sign_Language_Translator>
- Tips: one sign per clip, upper body and both hands visible, good light. If the webcam is mirrored, tick
  **Flip left-right**.
- Run locally: `cd app && pip install -r requirements.txt && python app.py` (needs `model.keras`, `stats.npz`
  and `config.json` from notebook 08's `hf_space.zip`).

---

## Tech stack

| Tool | Why |
|------|-----|
| Kaggle Notebooks | Dataset stays online; free CPU/GPU |
| MediaPipe 0.10.32 (Tasks API) | Hand, pose and face landmarks |
| OpenCV, NumPy, Pandas | Video frames, landmark arrays, tables |
| scikit-learn | Random Forest baseline, metrics, signer-grouped splits |
| TensorFlow 2.21 / Keras 3.13 | ANN, 1D-CNN, BiLSTM, BiGRU |
| Matplotlib, Seaborn | Graphs and confusion matrices |
| Gradio 6 + espeak-ng | Web app and speech |
| Hugging Face Spaces | Free app hosting |
| GitHub | Code and documentation |

---

## Repository structure

```
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_explore.ipynb            # Phase 1: dataset exploration, vocabulary
│   ├── 02_make_splits.ipynb        # Phase 2: frozen official + signer-independent splits
│   ├── 03_extract_landmarks.ipynb  # Phase 3: MediaPipe landmarks (Kaggle CPU, ~2 h)
│   ├── 04_baseline_rf.ipynb        # Phase 4: Random Forest baseline
│   ├── 05_train_models.ipynb       # Phase 5: ANN, 1D-CNN, BiLSTM, BiGRU; selection; ablations (3 seeds)
│   ├── 05b_final_model.ipynb       # Phase 5b: final model = 1D-CNN without face points
│   ├── 06_open_set.ipynb           # Phase 6: unknown-sign threshold τ (validation only)
│   ├── 07_evaluate.ipynb           # Phase 7: final test evaluation (test set used once)
│   ├── 08_export_app.ipynb         # Phase 8: pack the Space + check the app on real videos
│   └── ccp/04_ccp_models.ipynb     # single-notebook version submitted for the CCP (earlier run)
├── src/                            # shared code, written into every notebook
│   ├── data_loader.py · preprocessing.py · splits_and_openset.py · model.py · train.py · evaluate.py
├── app/                            # Hugging Face Space (Gradio)
│   ├── app.py · inference.py · requirements.txt · packages.txt · README_space.md
├── data/                           # notes + splits.csv only (videos stay on Kaggle)
├── results/                        # result tables and figures from the Kaggle runs
├── reports/                        # proposal, CCP report, slides
└── docs/project_notes.md
```

---

## How to run (Kaggle)

Import each notebook with **File → Import Notebook**, add the inputs, then **Save Version → Save & Run All
(Commit)**. Each notebook reads the saved outputs of earlier ones (**+ Add Input → Your Work → Notebooks**).

| Notebook | Inputs | Accelerator | Time |
|----------|--------|-------------|------|
| 01_explore | `wlasl-processed` | None | minutes |
| 02_make_splits | `wlasl-processed` | None | < 1 min |
| 03_extract_landmarks | `wlasl-processed`, 02 | None (Internet on) | ~2 h |
| 04_baseline_rf | 03 | None | minutes |
| 05_train_models | 03 | None or GPU | ~1.5 h on CPU |
| 05b_final_model | 03, 05 | None | ~10 min |
| 06_open_set | 03, 05b | None | minutes |
| 07_evaluate | 03, 04, 05, 05b, 06 | None | minutes |
| 08_export_app | `wlasl-processed`, 03, 05b, 06, 07 | None (Internet on) | ~15 min |

---

## Team

| Name | Roll number | GitHub |
|------|-------------|--------|
| Eman Muzammil | f2024cs038 | [Eman-Muzammil](https://github.com/Eman-Muzammil) |
| Rida Fatima | f2024cs045 | [ridaf7861-coder](https://github.com/ridaf7861-coder) |
| Hamna Aftab | f2024cs033 | [hamnaaftabch-ctrl](https://github.com/hamnaaftabch-ctrl) |
| Fatima Khan | f2024cs010 | [fatimakhan_221](https://github.com/fatima221flip) |

---

## References

The full list of 18 papers (2024–2026) and the literature table are in the project proposal (`reports/`).
Main dataset reference:

D. Li, C. Rodriguez, X. Yu, and H. Li, "Word-level deep sign language recognition from video:
A new large-scale dataset and methods comparison," in *Proc. IEEE WACV*, 2020, pp. 1459–1469.
