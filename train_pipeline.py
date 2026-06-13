#!/usr/bin/env python3
"""
Deepfake Audio Detection — Training Pipeline
MARS Open Projects 2026 | Problem Statement 2

Architecture  : EfficientNet-B0 fine-tuned on Mel-spectrograms
                + optional LCNN (Light CNN) head
Dataset       : Fake-or-Real (for-norm) | ASVspoof 2019 LA (optional)
Targets       : Accuracy ≥ 80%  |  EER ≤ 12%  |  F1 ≥ 80%  |  Per-class Acc ≥ 75%
"""

import os
import json
import argparse
import random
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchaudio
import torchaudio.transforms as T
import timm
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, roc_curve
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────────
    data_dir: str = "data/for-norm"          # Root of the for-norm dataset
    sample_rate: int = 16_000               # Resample everything to 16 kHz
    duration: float = 4.0                   # Fixed audio clip length (seconds)
    # Mel-spectrogram parameters
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 256                   # → ~250 time frames for 4-sec audio

    # ── Model ─────────────────────────────────────────────────────────────────
    backbone: str = "efficientnet_b0"       # Any timm model works here
    pretrained: bool = True

    # ── Training ──────────────────────────────────────────────────────────────
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    num_workers: int = 4
    use_weighted_sampler: bool = True       # Balanced mini-batches

    # ── SpecAugment ───────────────────────────────────────────────────────────
    use_spec_augment: bool = True
    time_mask_param: int = 40              # Max frames to mask per band
    freq_mask_param: int = 20             # Max mel bins to mask per band
    n_time_masks: int = 2
    n_freq_masks: int = 2

    # ── Mixup ─────────────────────────────────────────────────────────────────
    use_mixup: bool = False                # Enable for extra regularisation
    mixup_alpha: float = 0.4

    # ── Output ────────────────────────────────────────────────────────────────
    model_dir: str = "models"
    results_dir: str = "results"

    # ── Hardware ──────────────────────────────────────────────────────────────
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    seed: int = 42


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class AudioDataset(Dataset):
    """
    Loads audio files from the for-norm folder structure:
        <data_dir>/<split>/real/*.wav
        <data_dir>/<split>/fake/*.wav
    where <split> is one of {training, validation, testing}.

    Returns (mel_spectrogram [1×n_mels×T], label) pairs.
    Label: 0 = Real (Genuine), 1 = Fake (AI-generated)
    """

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(
        self,
        data_dir: str,
        split: str,
        config: Config,
        augment: bool = False,
    ):
        self.config = config
        self.augment = augment
        self.samples: List[Tuple[str, int]] = []

        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for label_name, label_idx in self.LABEL_MAP.items():
            label_dir = split_dir / label_name
            if label_dir.exists():
                for ext in ("*.wav", "*.flac", "*.mp3"):
                    for f in sorted(label_dir.glob(ext)):
                        self.samples.append((str(f), label_idx))

        if not self.samples:
            raise ValueError(f"No audio files found in {split_dir}")

        n_real = sum(1 for _, l in self.samples if l == 0)
        n_fake = sum(1 for _, l in self.samples if l == 1)
        print(f"[{split:10s}] {len(self.samples):5d} files  |  Real={n_real}  Fake={n_fake}")

        # ── Transforms ────────────────────────────────────────────────────────
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
            power=2.0,
        )
        self.amp_to_db = T.AmplitudeToDB(top_db=80)

        if augment and config.use_spec_augment:
            self.time_masking = T.TimeMasking(time_mask_param=config.time_mask_param)
            self.freq_masking = T.FrequencyMasking(freq_mask_param=config.freq_mask_param)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_and_preprocess(self, path: str) -> torch.Tensor:
        waveform, sr = torchaudio.load(path)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        # Resample
        if sr != self.config.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.config.sample_rate)
            waveform = resampler(waveform)

        # Pad / trim to fixed length
        target = int(self.config.sample_rate * self.config.duration)
        n = waveform.shape[1]
        if n < target:
            waveform = torch.nn.functional.pad(waveform, (0, target - n))
        else:
            # Random crop during training, centre crop otherwise
            if self.augment and n > target:
                start = random.randint(0, n - target)
            else:
                start = (n - target) // 2
            waveform = waveform[:, start : start + target]

        return waveform

    def _normalize(self, spec: torch.Tensor) -> torch.Tensor:
        """Per-sample min-max normalisation to [-1, 1]."""
        mn, mx = spec.min(), spec.max()
        if mx > mn:
            spec = 2.0 * (spec - mn) / (mx - mn) - 1.0
        return spec

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        waveform = self._load_and_preprocess(path)

        mel_spec = self.mel_transform(waveform)     # (1, n_mels, T)
        mel_spec = self.amp_to_db(mel_spec)

        if self.augment and self.config.use_spec_augment:
            for _ in range(self.config.n_time_masks):
                mel_spec = self.time_masking(mel_spec)
            for _ in range(self.config.n_freq_masks):
                mel_spec = self.freq_masking(mel_spec)

        mel_spec = self._normalize(mel_spec)
        return mel_spec, label

    @property
    def labels(self) -> List[int]:
        return [l for _, l in self.samples]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  MODEL
# ─────────────────────────────────────────────────────────────────────────────

class DeepfakeAudioDetector(nn.Module):
    """
    EfficientNet-B0 backbone (pretrained on ImageNet) adapted for
    single-channel mel-spectrograms + lightweight classification head.

    The first conv layer weight is summed across the 3 ImageNet channels so
    we retain pretrained spatial filters while accepting 1-channel input.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,          # Remove the classification head
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return 256-dim embedding (before final linear)."""
        feats = self.backbone(x)
        return self.head[:3](feats)        # Dropout → Linear → GELU


# ─────────────────────────────────────────────────────────────────────────────
# 4.  METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_eer(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER) from binary labels and soft fake-scores.

    Returns
    -------
    eer       : float  (0–1 range)
    threshold : float  optimal decision threshold at EER point
    """
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    return float(eer), float(thresholds[eer_idx])


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Full evaluation: loss, accuracy, F1, EER, confusion matrix."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_scores = [], [], []

    with torch.no_grad():
        for specs, labels in tqdm(loader, desc="  Eval", leave=False):
            specs, labels = specs.to(device), labels.to(device)
            logits = model(specs)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            probs = torch.softmax(logits, dim=1)
            fake_scores = probs[:, 1]
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_scores.extend(fake_scores.cpu().tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    eer, _ = compute_eer(all_labels, all_scores)
    cm   = confusion_matrix(all_labels, all_preds)
    per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-9)
    report = classification_report(
        all_labels, all_preds,
        target_names=["Real", "Fake"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "loss":              total_loss / len(loader),
        "accuracy":          float(acc),
        "macro_f1":          float(f1),
        "eer":               float(eer),
        "confusion_matrix":  cm.tolist(),
        "per_class_accuracy": {
            "Real": float(per_class_acc[0]),
            "Fake": float(per_class_acc[1]),
        },
        "classification_report": report,
    }
    return metrics, all_scores, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def mixup_batch(specs, labels, alpha: float = 0.4):
    """Apply Mixup augmentation at the batch level."""
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(specs.size(0), device=specs.device)
    mixed = lam * specs + (1 - lam) * specs[idx]
    labels_a, labels_b = labels, labels[idx]
    return mixed, labels_a, labels_b, lam


def mixup_criterion(criterion, logits, y_a, y_b, lam):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scheduler=None,
    use_mixup: bool = False,
    mixup_alpha: float = 0.4,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="  Train", leave=False)
    for specs, labels in pbar:
        specs, labels = specs.to(device), labels.to(device)

        if use_mixup:
            specs, la, lb, lam = mixup_batch(specs, labels, mixup_alpha)
            logits = model(specs)
            loss = mixup_criterion(criterion, logits, la, lb, lam)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(la.cpu().tolist())
        else:
            logits = model(specs)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(loader), float(acc)


def get_sampler(dataset: AudioDataset) -> WeightedRandomSampler:
    """Over-sample the minority class to produce balanced batches."""
    labels = dataset.labels
    n_real = labels.count(0)
    n_fake = labels.count(1)
    weights = [1.0 / n_real if l == 0 else 1.0 / n_fake for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return max(1e-3, step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history: Dict, save_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0, 0].plot(epochs, history["train_loss"], "b-o", ms=3, label="Train")
    axes[0, 0].plot(epochs, history["val_loss"],   "r-o", ms=3, label="Val")
    axes[0, 0].set_title("Loss"); axes[0, 0].legend(); axes[0, 0].set_xlabel("Epoch")

    axes[0, 1].plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", ms=3, label="Train")
    axes[0, 1].plot(epochs, [a * 100 for a in history["val_acc"]],   "r-o", ms=3, label="Val")
    axes[0, 1].axhline(y=80, color="grey", linestyle="--", alpha=0.7, label="Target 80%")
    axes[0, 1].set_title("Accuracy (%)"); axes[0, 1].legend(); axes[0, 1].set_xlabel("Epoch")

    axes[1, 0].plot(epochs, history["val_f1"], "g-o", ms=3)
    axes[1, 0].axhline(y=0.80, color="grey", linestyle="--", alpha=0.7, label="Target 0.80")
    axes[1, 0].set_title("Val Macro F1"); axes[1, 0].legend(); axes[1, 0].set_xlabel("Epoch")

    axes[1, 1].plot(epochs, [e * 100 for e in history["val_eer"]], "m-o", ms=3)
    axes[1, 1].axhline(y=12, color="red", linestyle="--", alpha=0.7, label="Max EER 12%")
    axes[1, 1].set_title("Val EER (%)"); axes[1, 1].legend(); axes[1, 1].set_xlabel("Epoch")

    plt.suptitle("Deepfake Audio Detector — Training History", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(cm: np.ndarray, save_dir: str, split: str = "test"):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"], ax=ax, linewidths=0.5)
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.75, f"n={cm[i,j]}", ha="center",
                    va="center", fontsize=8, color="dimgrey")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {split.title()} Set")
    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_matrix_{split}.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_roc_det(labels: np.ndarray, scores: np.ndarray, save_dir: str):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    fnr = 1 - tpr

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # ROC
    axes[0].plot(fpr, tpr, "b-", lw=2, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve"); axes[0].legend()

    # DET
    axes[1].plot(fpr * 100, fnr * 100, "r-", lw=2)
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer_val = (fpr[eer_idx] + fnr[eer_idx]) / 2 * 100
    axes[1].scatter([fpr[eer_idx] * 100], [fnr[eer_idx] * 100], s=80,
                    color="black", zorder=5, label=f"EER = {eer_val:.2f}%")
    axes[1].set_xlabel("False Acceptance Rate (%)"); axes[1].set_ylabel("False Rejection Rate (%)")
    axes[1].set_title("DET Curve"); axes[1].legend()

    plt.suptitle("ROC & DET Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_det_curves.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def visualise_spectrograms(dataset: AudioDataset, save_dir: str, n: int = 4):
    """Save sample mel-spectrograms for Real and Fake classes."""
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 6))
    shown = {0: 0, 1: 0}
    for spec, label in dataset:
        if shown[label] >= n:
            continue
        col = shown[label]
        row = label
        axes[row, col].imshow(spec.squeeze().numpy(), aspect="auto",
                              origin="lower", cmap="magma")
        axes[row, col].set_title(f"{'Real' if label == 0 else 'Fake'} #{col + 1}")
        axes[row, col].axis("off")
        shown[label] += 1
        if all(v >= n for v in shown.values()):
            break
    plt.suptitle("Sample Mel-Spectrograms", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "sample_spectrograms.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    cfg = Config()
    if args.data_dir:  cfg.data_dir   = args.data_dir
    if args.epochs:    cfg.epochs     = args.epochs
    if args.batch_size:cfg.batch_size = args.batch_size
    if args.lr:        cfg.lr         = args.lr
    if args.backbone:  cfg.backbone   = args.backbone

    os.makedirs(cfg.model_dir,   exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)

    # Reproducibility
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    print(f"\n{'='*60}")
    print(f"  Deepfake Audio Detector — MARS 2026")
    print(f"{'='*60}")
    print(f"  Device   : {cfg.device}")
    print(f"  Backbone : {cfg.backbone}  (pretrained={cfg.pretrained})")
    print(f"  Data     : {cfg.data_dir}")
    print(f"{'='*60}\n")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = AudioDataset(cfg.data_dir, "training",   cfg, augment=True)
    val_ds   = AudioDataset(cfg.data_dir, "validation", cfg, augment=False)
    test_ds  = AudioDataset(cfg.data_dir, "testing",    cfg, augment=False)

    # ── Visualise sample spectrograms ─────────────────────────────────────────
    visualise_spectrograms(train_ds, cfg.results_dir)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    sampler = get_sampler(train_ds) if cfg.use_weighted_sampler else None
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size,
        sampler=sampler, shuffle=(sampler is None),
        num_workers=cfg.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size * 2,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DeepfakeAudioDetector(
        backbone=cfg.backbone, pretrained=cfg.pretrained
    ).to(cfg.device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")

    # ── Loss  ─────────────────────────────────────────────────────────────────
    # Class-weighted loss to address potential imbalance
    n_real = train_ds.labels.count(0)
    n_fake = train_ds.labels.count(1)
    n_total = len(train_ds)
    w_real = n_total / (2.0 * n_real)
    w_fake = n_total / (2.0 * n_fake)
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float).to(cfg.device)
    print(f"  Class weights — Real: {w_real:.3f}  Fake: {w_fake:.3f}\n")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=cfg.label_smoothing
    )
    criterion_unweighted = nn.CrossEntropyLoss()   # for eval loss reporting

    # ── Optimiser & Scheduler ─────────────────────────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps  = cfg.epochs * len(train_loader)
    warmup_steps = 2 * len(train_loader)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {k: [] for k in
               ["train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "val_eer"]}
    best_val_f1, best_epoch = 0.0, 0

    for epoch in range(1, cfg.epochs + 1):
        print(f"Epoch {epoch:3d}/{cfg.epochs}")
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, cfg.device,
            scheduler=scheduler,
            use_mixup=cfg.use_mixup, mixup_alpha=cfg.mixup_alpha,
        )
        val_metrics, _, _ = evaluate(model, val_loader, criterion_unweighted, cfg.device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["macro_f1"])
        history["val_eer"].append(val_metrics["eer"])

        print(f"  Train  loss={train_loss:.4f}  acc={train_acc*100:.2f}%")
        print(f"  Val    loss={val_metrics['loss']:.4f}  acc={val_metrics['accuracy']*100:.2f}%  "
              f"F1={val_metrics['macro_f1']:.4f}  EER={val_metrics['eer']*100:.2f}%")

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch  = epoch
            torch.save(
                {
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics":      val_metrics,
                    "config":           asdict(cfg),
                },
                os.path.join(cfg.model_dir, "best_model.pt"),
            )
            print(f"  ✓ Saved best model  (F1={best_val_f1:.4f})")
        print()

    # ── Final evaluation on test set ──────────────────────────────────────────
    ckpt = torch.load(os.path.join(cfg.model_dir, "best_model.pt"), map_location=cfg.device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, test_scores, test_labels = evaluate(
        model, test_loader, criterion_unweighted, cfg.device
    )

    SEP = "=" * 60
    print(f"\n{SEP}\n  TEST SET RESULTS  (best epoch: {best_epoch})\n{SEP}")
    print(f"  Accuracy       : {test_metrics['accuracy']*100:.2f}%   [≥ 80%]")
    print(f"  Macro F1       : {test_metrics['macro_f1']:.4f}       [≥ 0.80]")
    print(f"  EER            : {test_metrics['eer']*100:.2f}%        [≤ 12%]")
    print(f"  Real Accuracy  : {test_metrics['per_class_accuracy']['Real']*100:.2f}%  [≥ 75%]")
    print(f"  Fake Accuracy  : {test_metrics['per_class_accuracy']['Fake']*100:.2f}%  [≥ 75%]")
    print()

    # Verification banner
    checks = {
        "Accuracy  ≥ 80%":         test_metrics["accuracy"]                              >= 0.80,
        "EER       ≤ 12%":         test_metrics["eer"]                                   <= 0.12,
        "Macro F1  ≥ 0.80":        test_metrics["macro_f1"]                              >= 0.80,
        "Real Acc  ≥ 75%":         test_metrics["per_class_accuracy"]["Real"]            >= 0.75,
        "Fake Acc  ≥ 75%":         test_metrics["per_class_accuracy"]["Fake"]            >= 0.75,
    }
    print(f"{SEP}\n  VERIFICATION CRITERIA\n{SEP}")
    for name, passed in checks.items():
        icon = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {icon}  {name}")
    all_ok = all(checks.values())
    print(f"\n  → {'ALL CRITERIA MET ✓' if all_ok else 'SOME CRITERIA FAILED ✗'}\n{SEP}\n")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_history(history, cfg.results_dir)
    plot_confusion_matrix(np.array(test_metrics["confusion_matrix"]), cfg.results_dir, "test")
    plot_roc_det(test_labels, test_scores, cfg.results_dir)

    # ── Save results JSON ─────────────────────────────────────────────────────
    results = {
        "best_epoch":        best_epoch,
        "val_best_f1":       best_val_f1,
        "test_metrics":      {
            k: v for k, v in test_metrics.items()
            if k != "classification_report"
        },
        "verification":      checks,
        "all_passed":        all_ok,
        "config":            asdict(cfg),
    }
    with open(os.path.join(cfg.results_dir, "metrics.json"), "w") as fp:
        json.dump(results, fp, indent=2)

    print(f"  Artefacts → {cfg.results_dir}/")
    print(f"  Model     → {cfg.model_dir}/best_model.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train Deepfake Audio Detector")
    ap.add_argument("--data_dir",   type=str,   default=None)
    ap.add_argument("--epochs",     type=int,   default=None)
    ap.add_argument("--batch_size", type=int,   default=None)
    ap.add_argument("--lr",         type=float, default=None)
    ap.add_argument("--backbone",   type=str,   default=None,
                    help="Any timm model, e.g. efficientnet_b0, resnet34")
    main(ap.parse_args())
