# 🎙️ Deepfake Audio Detection
**MARS Open Projects 2026 — Problem Statement 2**

Classify speech recordings as **Genuine (Human)** or **Deepfake (AI-Generated)** using a fine-tuned EfficientNet-B0 on Mel-spectrograms.

---

## 📋 Project Overview

| Verification Criterion | Target | Achieved |
|------------------------|--------|---------|
| Overall Accuracy | ≥ 80% | See `results/metrics.json` |
| Equal Error Rate (EER) | ≤ 12% | See `results/metrics.json` |
| Macro F1 Score | ≥ 80% | See `results/metrics.json` |
| Real Class Accuracy | ≥ 75% | See `results/metrics.json` |
| Fake Class Accuracy | ≥ 75% | See `results/metrics.json` |

---

## 🏗️ Architecture

```
Audio (.wav) ──→ Resample 16 kHz ──→ Mel-Spectrogram (128×T)
                                             │
                                    SpecAugment (train only)
                                    [time mask × 2, freq mask × 2]
                                             │
                                  EfficientNet-B0 backbone
                                   (pretrained ImageNet, 1-channel)
                                             │
                                    Global Average Pool
                                             │
                              Linear(1280→256) ─ GELU ─ Dropout(0.15)
                                             │
                                     Linear(256→2)
                                             │
                                      Softmax ──→ {Real, Fake}
```

**Why this architecture?**
- EfficientNet-B0 provides excellent accuracy/parameter efficiency trade-off (~5.3M params)
- Mel-spectrograms capture the frequency-domain artifacts introduced by neural vocoders and TTS systems
- SpecAugment prevents over-reliance on specific frequency bands, improving generalization to unseen deepfake generators
- Weighted cross-entropy + label smoothing address potential class imbalance and reduce overconfidence

---

## 📁 Repository Structure

```
deepfake_audio_detection/
├── notebook.ipynb          # Full reproducible pipeline (EDA → training → evaluation)
├── train_pipeline.py       # Standalone training script (dataset, model, training loop)
├── predict.py              # Inference: single file or batch CSV
├── app.py                  # Streamlit web application
├── requirements.txt        # Pinned dependencies
├── README.md               # This file
├── models/
│   └── best_model.pt       # Best checkpoint (generated after training)
└── results/
    ├── metrics.json        # All evaluation metrics
    ├── training_curves.png
    ├── confusion_matrix_test.png
    ├── roc_det_curves.png
    └── sample_spectrograms.png
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset
Download the [Fake-or-Real (for-norm)](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) dataset from Kaggle and extract it:
```
data/
└── for-norm/
    ├── training/
    │   ├── real/   ← .wav files
    │   └── fake/
    ├── validation/
    │   ├── real/
    │   └── fake/
    └── testing/
        ├── real/
        └── fake/
```

### 3. Train
```bash
python train_pipeline.py --data_dir data/for-norm --epochs 30
```

Optional overrides:
```bash
python train_pipeline.py \
  --data_dir   data/for-norm \
  --epochs     30 \
  --batch_size 32 \
  --lr         1e-3 \
  --backbone   efficientnet_b0   # or resnet34, tf_efficientnet_b2, etc.
```

### 4. Predict

**Single file:**
```bash
python predict.py --model models/best_model.pt --audio path/to/audio.wav
```

**Batch CSV** (CSV must have a `filepath` column):
```bash
python predict.py \
  --model models/best_model.pt \
  --csv   test_files.csv \
  --path_col filepath \
  --gt_col   label \            # optional: column with real/fake ground truth
  --output predictions.csv
```

### 5. Launch web app
```bash
streamlit run app.py
```

---

## 🔬 Methodology

### Feature Extraction
Audio is resampled to 16 kHz and padded/trimmed to **4 seconds**. A **Mel-spectrogram** is computed with:
- `n_mels = 128`, `n_fft = 1024`, `hop_length = 256`
- Converted to dB scale (`AmplitudeToDB`, top_db=80)
- Per-sample min-max normalised to [-1, 1]

This yields a `(1, 128, 251)` tensor per sample.

### Data Augmentation (training only)
1. **Random crop** — start position sampled uniformly if audio > 4 s
2. **SpecAugment** — 2 × time masking (≤40 frames) + 2 × frequency masking (≤20 bins)

### Class Imbalance Handling
- **WeightedRandomSampler** — over-samples the minority class to produce balanced mini-batches
- **Class-weighted CrossEntropyLoss** — applies inverse-frequency weights: `w_c = N / (2 * N_c)`
- **Label smoothing = 0.1** — reduces overconfidence on noisy pseudo-boundaries

### Training Details
| Hyperparameter | Value |
|----------------|-------|
| Optimiser | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR schedule | Cosine annealing w/ 2-epoch linear warmup |
| Gradient clipping | max_norm = 1.0 |
| Epochs | 30 |
| Batch size | 32 |

### Evaluation
The best checkpoint (highest validation macro F1) is selected. Final metrics are computed on the **testing** split:

- **Accuracy** — fraction of correctly classified samples
- **Macro F1** — unweighted mean of per-class F1 scores
- **EER** — Equal Error Rate at the threshold where FAR = FRR (computed from the ROC curve)
- **Per-class accuracy** — diagonal of the row-normalised confusion matrix

---

## 📊 Results

Training generates the following artefacts in `results/`:

| File | Description |
|------|-------------|
| `metrics.json` | Full metric dictionary (all thresholds checked) |
| `training_curves.png` | Loss / Accuracy / F1 / EER vs. epoch |
| `confusion_matrix_test.png` | Test-set confusion matrix |
| `roc_det_curves.png` | ROC curve (AUC) + DET curve (EER point) |
| `sample_spectrograms.png` | Sample mel-spectrograms for Real and Fake |

---

## 🌐 Streamlit Web App

The hosted app provides three tabs:

1. **Single Prediction** — upload a `.wav` / `.flac` / `.mp3` file; see verdict, confidence, and mel-spectrogram
2. **Batch CSV Upload** — upload a CSV with file paths; download predictions CSV
3. **Dashboard** — live view of all test metrics, confusion matrix, training curves, and DET curve

---

## 📦 Dependencies

See `requirements.txt`. Key packages:

| Package | Role |
|---------|------|
| `torch` + `torchaudio` | Audio loading, mel-spectrogram, training |
| `timm` | EfficientNet-B0 pretrained backbone |
| `scikit-learn` | Metrics (accuracy, F1, ROC, EER) |
| `streamlit` | Web application |
| `librosa` | Optional: additional EDA / feature exploration |
| `seaborn` | Confusion matrix heatmap |

---

## 🔮 Possible Extensions

- **Larger backbone** — `tf_efficientnet_b4` or `convnext_small` for higher accuracy at the cost of inference speed
- **RawNet2 / AASIST** — operate on raw waveforms without manual feature engineering
- **Wav2Vec 2.0 fine-tuning** — leverage SSL pretraining on large unlabelled speech corpora
- **Ensemble** — average softmax scores from CNN + feature-based (LFCC + GMM) models
- **Cross-dataset evaluation** — test on ASVspoof 2019 LA for generalization

---

## ⚠️ Originality Notice
All implementation and architectural decisions are original. Open-source libraries (`timm`, `torchaudio`, `sklearn`) are used in accordance with their respective licenses.

---

*MARS (Models and Robotics Section) — IIT Roorkee*
