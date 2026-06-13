"""
Deepfake Audio Detection — Streamlit Web App
MARS Open Projects 2026 | Problem Statement 2

Design: forensic-scanner aesthetic — deep navy + electric cyan + verdict red/green
Run: streamlit run app.py
"""

import os, io, json, tempfile, random
from pathlib import Path
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# ─── Optional heavy imports (graceful degradation if model missing) ───────────
try:
    import torch
    import torch.nn as nn
    import torchaudio
    import torchaudio.transforms as T
    import timm
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import (
        accuracy_score, f1_score, classification_report,
        confusion_matrix, roc_curve, auc
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SonicVerify · Deepfake Audio Detector",
    page_icon="🎙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN TOKENS  — forensic-scanner palette
# Deep navy bg, electric-cyan accent, verdict colours, mono data font
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root tokens ── */
:root {
    --navy:     #070D1A;
    --navy-1:   #0C1628;
    --navy-2:   #132038;
    --navy-3:   #1A2D4A;
    --cyan:     #00D4FF;
    --cyan-dim: #0099BB;
    --green:    #00E676;
    --red:      #FF4B4B;
    --amber:    #FFB300;
    --text-1:   #E8F0FE;
    --text-2:   #8BA3C7;
    --text-3:   #4A6380;
    --border:   rgba(0,212,255,0.12);
    --glow:     0 0 20px rgba(0,212,255,0.15);
    --r:        10px;
}

/* ── Global overrides ── */
.stApp { background: var(--navy); color: var(--text-1); }
.main .block-container { max-width: 1280px; padding: 1.5rem 2rem; }
h1,h2,h3,h4 { font-family: 'Inter', sans-serif; }
p, li, label, .stMarkdown { font-family: 'Inter', sans-serif; color: var(--text-1); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--navy-1) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-1) !important; }

/* ── Header ── */
.sv-hero {
    background: linear-gradient(135deg, var(--navy-2) 0%, var(--navy-3) 100%);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 2rem 2.5rem 1.6rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--glow);
}
.sv-hero::before {
    content: '';
    position: absolute; top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--cyan);
    border-radius: var(--r) 0 0 var(--r);
}
.sv-hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 2.1rem; font-weight: 700;
    color: #fff; margin: 0; letter-spacing: -0.03em;
}
.sv-hero-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem; color: var(--text-2);
    margin: 0.4rem 0 0; letter-spacing: 0.04em;
}
.sv-badge {
    display: inline-block;
    background: rgba(0,212,255,0.12);
    border: 1px solid rgba(0,212,255,0.3);
    color: var(--cyan);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem; font-weight: 600;
    padding: 0.2rem 0.65rem;
    border-radius: 20px; margin: 0.6rem 0.3rem 0 0;
    letter-spacing: 0.06em; text-transform: uppercase;
}

/* ── Verdict cards ── */
.sv-verdict-real {
    background: linear-gradient(135deg, rgba(0,230,118,0.08), rgba(0,230,118,0.04));
    border: 1.5px solid rgba(0,230,118,0.5);
    border-radius: var(--r);
    padding: 1.4rem 1.8rem;
    box-shadow: 0 0 30px rgba(0,230,118,0.08);
}
.sv-verdict-fake {
    background: linear-gradient(135deg, rgba(255,75,75,0.1), rgba(255,75,75,0.04));
    border: 1.5px solid rgba(255,75,75,0.5);
    border-radius: var(--r);
    padding: 1.4rem 1.8rem;
    box-shadow: 0 0 30px rgba(255,75,75,0.1);
}
.sv-verdict-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.6rem; font-weight: 700; margin: 0;
}
.sv-verdict-conf {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem; color: var(--text-2); margin-top: 0.3rem;
}

/* ── Score bar ── */
.sv-bar-wrap { margin: 0.5rem 0 0.9rem; }
.sv-bar-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; color: var(--text-2);
    display: flex; justify-content: space-between; margin-bottom: 0.3rem;
}
.sv-bar-bg {
    background: rgba(255,255,255,0.07);
    border-radius: 6px; height: 10px; overflow: hidden;
}
.sv-bar-fill-real {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, #00A854, #00E676);
    transition: width 0.6s ease;
}
.sv-bar-fill-fake {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, #CC2200, #FF4B4B);
    transition: width 0.6s ease;
}

/* ── Info cards ── */
.sv-card {
    background: var(--navy-2);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 1.1rem 1.3rem;
    box-shadow: var(--glow);
}
.sv-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem; letter-spacing: 0.12em;
    color: var(--cyan); text-transform: uppercase; margin-bottom: 0.4rem;
}
.sv-card-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem; font-weight: 600; color: #fff; margin: 0;
}
.sv-card-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem; color: var(--text-3); margin-top: 0.2rem;
}

/* ── Table ── */
.sv-table {
    width: 100%; border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
}
.sv-table th {
    color: var(--cyan); text-transform: uppercase;
    font-size: 0.7rem; letter-spacing: 0.1em;
    border-bottom: 1px solid var(--border);
    padding: 0.6rem 0.8rem; text-align: left;
}
.sv-table td {
    color: var(--text-1); padding: 0.55rem 0.8rem;
    border-bottom: 1px solid rgba(255,255,255,0.04);
}
.sv-table tr:hover td { background: rgba(0,212,255,0.04); }
.sv-pass { color: var(--green); font-weight: 600; }
.sv-fail { color: var(--red);   font-weight: 600; }

/* ── Divider ── */
.sv-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 1.5rem 0;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] section {
    background: var(--navy-2) !important;
    border: 1.5px dashed var(--cyan-dim) !important;
    border-radius: var(--r) !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--cyan) !important;
    background: var(--navy-3) !important;
}

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    background: var(--navy-1) !important;
    border-radius: 8px 8px 0 0;
    border-bottom: 1px solid var(--border);
    gap: 0 !important;
}
[data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.87rem !important; font-weight: 500 !important;
    color: var(--text-2) !important;
    background: transparent !important;
    border: none !important; padding: 0.8rem 1.4rem !important;
}
[aria-selected="true"] {
    color: var(--cyan) !important;
    border-bottom: 2px solid var(--cyan) !important;
}

/* ── Slider / inputs ── */
[data-baseweb="slider"] { color: var(--cyan) !important; }
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: var(--navy-2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-1) !important;
    border-radius: 6px !important;
}

/* ── Audio player ── */
audio {
    width: 100%;
    filter: invert(1) hue-rotate(180deg);
    border-radius: 6px;
    margin-bottom: 0.6rem;
}

/* ── Metric ── */
[data-testid="stMetric"] {
    background: var(--navy-2);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 0.8rem 1rem;
}
[data-testid="stMetricLabel"] { color: var(--text-2) !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: var(--cyan) !important; font-family: 'JetBrains Mono' !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

class DeepfakeAudioDetector(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, backbone="efficientnet_b0", num_classes=2, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=False, in_chans=1, num_classes=0, global_pool="avg"
        )
        feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256), nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.head(self.backbone(x))


@st.cache_resource(show_spinner="Loading model weights…")
def load_model(model_path):
    if not TORCH_AVAILABLE:
        return None, None
    if not os.path.exists(model_path):
        return None, None
    ckpt = torch.load(model_path, map_location="cpu")
    saved = ckpt.get("config", {})

    class Cfg:
        sample_rate = saved.get("sample_rate", 16000)
        duration    = saved.get("duration",    4.0)
        n_mels      = saved.get("n_mels",      128)
        n_fft       = saved.get("n_fft",       1024)
        hop_length  = saved.get("hop_length",  256)
        backbone    = saved.get("backbone",    "efficientnet_b0")
        device      = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = Cfg()
    model = DeepfakeAudioDetector(backbone=cfg.backbone)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(cfg.device)
    return model, cfg


def preprocess(path, cfg):
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(0, keepdim=True)
    if sr != cfg.sample_rate:
        waveform = T.Resample(sr, cfg.sample_rate)(waveform)
    target = int(cfg.sample_rate * cfg.duration)
    n = waveform.shape[1]
    if n < target:
        waveform = torch.nn.functional.pad(waveform, (0, target - n))
    else:
        start = (n - target) // 2
        waveform = waveform[:, start:start + target]
    mel = T.MelSpectrogram(
        sample_rate=cfg.sample_rate, n_fft=cfg.n_fft,
        hop_length=cfg.hop_length, n_mels=cfg.n_mels, power=2.0
    )(waveform)
    mel = T.AmplitudeToDB(top_db=80)(mel)
    mn, mx = mel.min(), mel.max()
    if mx > mn:
        mel = 2.0 * (mel - mn) / (mx - mn) - 1.0
    return mel.unsqueeze(0)


@torch.no_grad()
def predict(model, cfg, path, threshold=0.5):
    tensor = preprocess(path, cfg).to(cfg.device)
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1).squeeze()
    fake_s = float(probs[1].item())
    real_s = float(probs[0].item())
    is_fake = fake_s >= threshold
    return {
        "label":      1 if is_fake else 0,
        "label_name": "Deepfake (AI-Generated)" if is_fake else "Genuine (Human)",
        "is_fake":    is_fake,
        "fake_score": fake_s,
        "real_score": real_s,
        "confidence": fake_s if is_fake else real_s,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHART HELPERS  (dark-themed matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

PLOT_BG   = "#0C1628"
PLOT_AX   = "#132038"
TEXT_COL  = "#8BA3C7"
CYAN_COL  = "#00D4FF"
GREEN_COL = "#00E676"
RED_COL   = "#FF4B4B"


def _base_fig(w=7, h=3):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(PLOT_AX)
    for sp in ax.spines.values():
        sp.set_color("#1A2D4A")
    ax.tick_params(colors=TEXT_COL, labelsize=8)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color("#E8F0FE")
    return fig, ax


def fig_mel(spec_np, filename):
    fig, ax = _base_fig(w=8, h=2.8)
    im = ax.imshow(spec_np, aspect="auto", origin="lower", cmap="inferno")
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bin")
    ax.set_title(f"Mel-Spectrogram  ·  {filename}", fontsize=10,
                 fontfamily="monospace")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(colors=TEXT_COL, labelsize=7)
    plt.tight_layout(pad=0.5)
    return fig


def fig_confusion(cm):
    fig, ax = _base_fig(w=5, h=4)
    import seaborn as sns
    norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(norm, annot=True, fmt=".1%", cmap="YlOrRd",
                xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"],
                ax=ax, linewidths=0.5, linecolor="#0C1628",
                annot_kws={"size": 12, "family": "monospace"})
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.72, f"n={cm[i,j]}",
                    ha="center", va="center", fontsize=8, color="#8BA3C7")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Test Set", fontsize=11)
    plt.tight_layout(pad=0.5)
    return fig


def fig_roc(fpr, tpr, roc_auc, eer_x, eer_y):
    fig, ax = _base_fig(w=5, h=4)
    ax.plot(fpr, tpr, color=CYAN_COL, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color=TEXT_COL, lw=1, linestyle="--", alpha=0.5)
    ax.scatter([eer_x], [eer_y], color=RED_COL, s=70, zorder=5,
               label=f"EER = {(eer_x+eer_y)/2*100:.1f}%")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=11)
    ax.legend(fontsize=9, facecolor=PLOT_AX, labelcolor=TEXT_COL)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout(pad=0.5)
    return fig


def fig_training(history):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    fig.patch.set_facecolor(PLOT_BG)
    epochs = range(1, len(history["train_loss"]) + 1)

    plots = [
        (axes[0,0], "train_loss", "val_loss",  "Loss",          None,  None),
        (axes[0,1], "train_acc",  "val_acc",   "Accuracy",      0.80,  "Target 80%"),
        (axes[1,0], None,         "val_f1",    "Val Macro F1",  0.80,  "Target 0.80"),
        (axes[1,1], None,         "val_eer",   "Val EER",       0.12,  "Max 12%"),
    ]
    for ax, train_k, val_k, title, tgt, tgt_lbl in plots:
        ax.set_facecolor(PLOT_AX)
        for sp in ax.spines.values(): sp.set_color("#1A2D4A")
        ax.tick_params(colors=TEXT_COL, labelsize=7)
        ax.title.set_color("#E8F0FE")
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        if train_k and train_k in history:
            scale = 100 if "acc" in train_k else 1
            ax.plot(epochs, [v*scale for v in history[train_k]],
                    color=CYAN_COL, lw=1.5, label="Train")
        if val_k and val_k in history:
            scale = 100 if "acc" in val_k else (100 if "eer" in val_k else 1)
            ax.plot(epochs, [v*scale for v in history[val_k]],
                    color=GREEN_COL, lw=1.5, label="Val")
        if tgt:
            scale = 100 if "acc" in (val_k or "") or "eer" in (val_k or "") else 1
            ax.axhline(tgt * scale, color=RED_COL, ls="--", lw=1, alpha=0.7, label=tgt_lbl)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, facecolor=PLOT_AX, labelcolor=TEXT_COL)
        ax.set_xlabel("Epoch", fontsize=8)

    plt.suptitle("Training History", color="#E8F0FE", fontsize=12, fontweight="bold")
    plt.tight_layout(pad=0.8)
    return fig


def fig_score_gauge(fake_score):
    """Semicircular gauge showing fake probability."""
    fig, ax = plt.subplots(figsize=(4, 2.4), subplot_kw=dict(polar=False))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")
    ax.axis("off")

    theta = np.linspace(np.pi, 0, 200)
    r_outer, r_inner = 1.0, 0.55
    # Background track
    ax.plot(np.cos(theta), np.sin(theta), color="#1A2D4A", lw=28, solid_capstyle="round")
    # Fill
    fill_theta = np.linspace(np.pi, np.pi - fake_score * np.pi, 200)
    colour = RED_COL if fake_score >= 0.5 else GREEN_COL
    ax.plot(np.cos(fill_theta), np.sin(fill_theta),
            color=colour, lw=28, solid_capstyle="round")
    # Needle
    angle = np.pi - fake_score * np.pi
    ax.annotate("", xy=(0.72 * np.cos(angle), 0.72 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="white", lw=2.0))
    # Centre text
    ax.text(0, -0.22, f"{fake_score*100:.1f}%",
            ha="center", va="center", fontsize=16, fontweight="bold",
            color=colour, fontfamily="monospace")
    ax.text(0, -0.52, "FAKE PROBABILITY",
            ha="center", va="center", fontsize=6.5,
            color=TEXT_COL, fontfamily="monospace", letter_spacing=0.1)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.7, 1.1)
    plt.tight_layout(pad=0)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
<div style='text-align:center; padding:1rem 0 0.5rem'>
  <div style='font-family:JetBrains Mono,monospace; font-size:1.3rem;
              font-weight:700; color:#00D4FF; letter-spacing:0.1em'>SONICVERIFY</div>
  <div style='font-family:Inter,sans-serif; font-size:0.72rem;
              color:#4A6380; letter-spacing:0.12em; margin-top:0.2rem'>
    MARS · OPEN PROJECTS 2026
  </div>
</div>
""", unsafe_allow_html=True)
    st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)

    st.markdown("**⚙ Configuration**")
    model_path = st.text_input("Model path", value="models/best_model.pt",
                                help="Path to best_model.pt generated by train_pipeline.py")
    threshold  = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                            help="Probability above which audio is flagged as deepfake")

    st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
<div style='font-family:Inter,sans-serif; font-size:0.8rem; color:#4A6380; line-height:1.7'>
<b style='color:#8BA3C7'>Architecture</b><br>
EfficientNet-B0 on Mel-spectrograms<br><br>
<b style='color:#8BA3C7'>Dataset</b><br>
Fake-or-Real (for-norm)<br><br>
<b style='color:#8BA3C7'>Thresholds</b><br>
Accuracy ≥ 80%<br>
EER ≤ 12%<br>
F1 ≥ 80%<br>
Per-class Acc ≥ 75%
</div>
""", unsafe_allow_html=True)

model, cfg = load_model(model_path)
model_loaded = model is not None

# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="sv-hero">
  <div class="sv-hero-title">🎙 SonicVerify</div>
  <div class="sv-hero-sub">FORENSIC DEEPFAKE AUDIO ANALYSIS SYSTEM</div>
  <span class="sv-badge">Machine Learning</span>
  <span class="sv-badge">Deep Learning</span>
  <span class="sv-badge">Audio Processing</span>
  <span class="sv-badge">MARS 2026</span>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.warning(
        f"⚠️  Model not found at **`{model_path}`**. "
        "Train it first: `python train_pipeline.py --data_dir data/for-norm` — "
        "then refresh. Upload & UI features still work."
    )

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────

tab_single, tab_batch, tab_dash = st.tabs([
    "  🔍  Analyse Audio  ",
    "  📋  Batch Upload   ",
    "  📊  Dashboard      ",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — SINGLE AUDIO
# ═════════════════════════════════════════════════════════════════════════════

with tab_single:
    st.markdown("#### Upload an audio file")

    uploaded = st.file_uploader(
        "Drag and drop or click to browse",
        type=["wav", "flac", "mp3"],
        key="single",
        label_visibility="collapsed",
    )

    if uploaded:
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        # ── Layout: left results | right spectrogram ──────────────────────
        col_l, col_r = st.columns([1, 1.3], gap="large")

        with col_l:
            st.markdown(
                f'<div style="font-family:JetBrains Mono,monospace; font-size:0.8rem;'
                f' color:#4A6380; margin-bottom:0.4rem">FILE: {uploaded.name}</div>',
                unsafe_allow_html=True,
            )
            st.audio(tmp_path)

            if model_loaded and TORCH_AVAILABLE:
                with st.spinner("Scanning audio fingerprint…"):
                    result = predict(model, cfg, tmp_path, threshold)

                vclass = "sv-verdict-fake" if result["is_fake"] else "sv-verdict-real"
                icon   = "🚨" if result["is_fake"] else "✅"
                color  = RED_COL if result["is_fake"] else GREEN_COL

                st.markdown(
                    f'<div class="{vclass}">'
                    f'<div class="sv-verdict-title" style="color:{color}">'
                    f'{icon}  {result["label_name"]}</div>'
                    f'<div class="sv-verdict-conf">'
                    f'Confidence: {result["confidence"]*100:.1f}%  ·  '
                    f'Threshold: {threshold:.2f}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("<br>", unsafe_allow_html=True)

                # Score bars
                for lbl, score, fill_cls in [
                    ("GENUINE",      result["real_score"], "sv-bar-fill-real"),
                    ("AI-GENERATED", result["fake_score"], "sv-bar-fill-fake"),
                ]:
                    pct = score * 100
                    st.markdown(
                        f'<div class="sv-bar-wrap">'
                        f'<div class="sv-bar-label"><span>{lbl}</span>'
                        f'<span>{pct:.1f}%</span></div>'
                        f'<div class="sv-bar-bg">'
                        f'<div class="{fill_cls}" style="width:{pct:.1f}%"></div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )

                # Gauge
                fig_g = fig_score_gauge(result["fake_score"])
                st.pyplot(fig_g, use_container_width=False)
                plt.close()

            else:
                st.info("Load a trained model to see the verdict.")

        with col_r:
            # Mel-spectrogram (works without model)
            if TORCH_AVAILABLE:
                try:
                    wf, sr = torchaudio.load(tmp_path)
                    if wf.shape[0] > 1:
                        wf = wf.mean(0, keepdim=True)
                    if sr != 16000:
                        wf = T.Resample(sr, 16000)(wf)
                    target = 16000 * 4
                    n = wf.shape[1]
                    if n < target:
                        wf = torch.nn.functional.pad(wf, (0, target - n))
                    else:
                        wf = wf[:, (n-target)//2:(n-target)//2+target]
                    mel = T.MelSpectrogram(
                        sample_rate=16000, n_fft=1024, hop_length=256, n_mels=128
                    )(wf)
                    mel_db = T.AmplitudeToDB(top_db=80)(mel).squeeze().numpy()
                    fig_s  = fig_mel(mel_db, uploaded.name)
                    st.pyplot(fig_s, use_container_width=True)
                    plt.close()
                except Exception as e:
                    st.warning(f"Could not render spectrogram: {e}")

            # Feature breakdown table (when prediction available)
            if model_loaded and TORCH_AVAILABLE and "result" in dir():
                st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)
                st.markdown(
                    '<div style="font-family:JetBrains Mono,monospace; font-size:0.7rem;'
                    ' color:#00D4FF; letter-spacing:0.1em; text-transform:uppercase;'
                    ' margin-bottom:0.5rem">Evidence Summary</div>',
                    unsafe_allow_html=True,
                )
                rows = [
                    ("Signal",          "Value",                 "Interpretation"),
                    ("fake_probability", f"{result['fake_score']:.4f}", "Prob of AI origin"),
                    ("real_probability", f"{result['real_score']:.4f}", "Prob of human origin"),
                    ("decision_threshold", f"{threshold:.2f}",  "Configured cutoff"),
                    ("verdict",          result["label_name"],   "Final classification"),
                    ("confidence",       f"{result['confidence']*100:.2f}%", "Confidence in verdict"),
                ]
                header_row = rows[0]
                data_rows  = rows[1:]
                html_rows  = "".join(
                    f"<tr><td>{s}</td><td><b>{v}</b></td><td style='color:#4A6380'>{i}</td></tr>"
                    for s, v, i in data_rows
                )
                st.markdown(
                    f'<table class="sv-table">'
                    f'<tr>{"".join(f"<th>{h}</th>" for h in header_row)}</tr>'
                    f'{html_rows}</table>',
                    unsafe_allow_html=True,
                )

        os.unlink(tmp_path)

    else:
        st.markdown("""
<div style='text-align:center; padding:3rem 0; color:#4A6380;
            font-family:Inter,sans-serif;'>
  <div style='font-size:3rem'>🎙</div>
  <div style='font-size:0.95rem; margin-top:0.8rem'>
    Drop a <code>.wav</code>, <code>.flac</code>, or <code>.mp3</code> file above<br>
    to analyse its authenticity
  </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH CSV
# ═════════════════════════════════════════════════════════════════════════════

with tab_batch:
    st.markdown("#### Batch prediction from CSV")
    st.markdown(
        '<div style="font-family:Inter,sans-serif; font-size:0.88rem; color:#8BA3C7;">'
        'Upload a CSV with a column containing absolute paths to audio files. '
        'Optionally include a ground-truth column for accuracy reporting.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    csv_file = st.file_uploader("CSV file", type=["csv"], key="batch",
                                 label_visibility="collapsed")

    if csv_file:
        df_in = pd.read_csv(csv_file)
        st.markdown(f'<div class="sv-card"><div class="sv-card-title">Preview</div></div>',
                    unsafe_allow_html=True)
        st.dataframe(df_in.head(5), use_container_width=True)

        col_a, col_b = st.columns(2)
        path_col = col_a.selectbox("Column with audio paths", df_in.columns.tolist())
        gt_col   = col_b.selectbox("Ground-truth column (optional)",
                                    ["— None —"] + df_in.columns.tolist())

        if st.button("▶  Run Batch Analysis", type="primary"):
            if not model_loaded:
                st.error("Model not loaded. Check the path in the sidebar.")
            else:
                paths = df_in[path_col].tolist()
                rows  = []
                progress_bar = st.progress(0.0, text="Analysing…")
                for i, p in enumerate(paths):
                    progress_bar.progress((i + 1) / len(paths),
                                          text=f"File {i+1}/{len(paths)}")
                    try:
                        res = predict(model, cfg, str(p), threshold)
                        rows.append({
                            "filepath":   p,
                            "label":      res["label"],
                            "verdict":    res["label_name"],
                            "real_score": f"{res['real_score']:.4f}",
                            "fake_score": f"{res['fake_score']:.4f}",
                            "confidence": f"{res['confidence']*100:.1f}%",
                        })
                    except Exception as e:
                        rows.append({"filepath": p, "label": -1,
                                     "verdict": f"ERROR: {e}",
                                     "real_score": "—", "fake_score": "—",
                                     "confidence": "—"})
                progress_bar.empty()
                out_df = pd.DataFrame(rows)

                # Summary KPIs
                n_real = (out_df["label"] == 0).sum()
                n_fake = (out_df["label"] == 1).sum()
                n_err  = (out_df["label"] == -1).sum()

                kc1, kc2, kc3, kc4 = st.columns(4)
                for col, val, lbl in [
                    (kc1, len(out_df), "Total Files"),
                    (kc2, n_real,      "Genuine"),
                    (kc3, n_fake,      "Deepfake"),
                    (kc4, n_err,       "Errors"),
                ]:
                    col.markdown(
                        f'<div class="sv-card">'
                        f'<div class="sv-card-title">{lbl}</div>'
                        f'<div class="sv-card-val">{val}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<br>", unsafe_allow_html=True)
                st.dataframe(out_df, use_container_width=True)

                # Accuracy if GT provided
                if gt_col != "— None —":
                    gt_map  = {"real":0,"genuine":0,"fake":1,"spoof":1,"deepfake":1}
                    y_true  = df_in[gt_col].astype(str).str.lower().map(gt_map)
                    y_pred  = out_df["label"]
                    mask    = y_true.notna() & (y_pred >= 0)
                    if mask.sum() > 0 and SKLEARN_AVAILABLE:
                        acc = accuracy_score(y_true[mask], y_pred[mask])
                        f1  = f1_score(y_true[mask], y_pred[mask],
                                       average="macro", zero_division=0)
                        mc1, mc2 = st.columns(2)
                        mc1.metric("Accuracy", f"{acc*100:.2f}%")
                        mc2.metric("Macro F1", f"{f1:.4f}")
                        st.code(classification_report(
                            y_true[mask], y_pred[mask],
                            target_names=["Real","Fake"], zero_division=0
                        ))

                csv_bytes = out_df.to_csv(index=False).encode()
                st.download_button("⬇  Download predictions.csv",
                                   data=csv_bytes, file_name="predictions.csv",
                                   mime="text/csv", type="primary")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

with tab_dash:
    st.markdown("#### Model Performance Dashboard")

    metrics_path = "results/metrics.json"

    if not os.path.exists(metrics_path):
        st.info(
            "No results found. Train the model to populate this dashboard:\n"
            "```\npython train_pipeline.py --data_dir data/for-norm\n```"
        )
    else:
        with open(metrics_path) as f:
            metrics = json.load(f)

        tm  = metrics.get("test_metrics", {})
        ver = metrics.get("verification", {})
        pca = tm.get("per_class_accuracy", {})

        # ── KPI row ───────────────────────────────────────────────────────────
        kpis = [
            ("Accuracy",    f"{tm.get('accuracy',0)*100:.2f}%",   "≥ 80%",   tm.get('accuracy',0)>=0.80),
            ("Macro F1",    f"{tm.get('macro_f1',0):.4f}",        "≥ 0.80",  tm.get('macro_f1',0)>=0.80),
            ("EER",         f"{tm.get('eer',0)*100:.2f}%",        "≤ 12%",   tm.get('eer',0)<=0.12),
            ("Best Epoch",  str(metrics.get("best_epoch","—")),   "",        True),
        ]
        cols = st.columns(4)
        for col, (lbl, val, tgt, ok) in zip(cols, kpis):
            border = f"border-top:3px solid {GREEN_COL if ok else RED_COL}"
            col.markdown(
                f'<div class="sv-card" style="{border}">'
                f'<div class="sv-card-title">{lbl}</div>'
                f'<div class="sv-card-val">{val}</div>'
                f'<div class="sv-card-sub">{tgt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Per-class accuracy ────────────────────────────────────────────────
        pc_cols = st.columns(2)
        for col, cls in zip(pc_cols, ["Real", "Fake"]):
            v   = pca.get(cls, 0) * 100
            ok  = v >= 75
            col.markdown(
                f'<div class="sv-card">'
                f'<div class="sv-card-title">{cls} Class Accuracy</div>'
                f'<div class="sv-card-val" style="color:{"#00E676" if ok else "#FF4B4B"}">{v:.2f}%</div>'
                f'<div class="sv-card-sub">{"✓ Above" if ok else "✗ Below"} 75% threshold</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)

        # ── Verification table ─────────────────────────────────────────────────
        st.markdown(
            '<div style="font-family:JetBrains Mono,monospace; font-size:0.7rem;'
            ' color:#00D4FF; letter-spacing:0.1em; text-transform:uppercase;'
            ' margin-bottom:0.6rem">Verification Criteria</div>',
            unsafe_allow_html=True,
        )
        rows_html = ""
        for criterion, passed in ver.items():
            icon = f'<span class="sv-pass">✓ PASS</span>' if passed else f'<span class="sv-fail">✗ FAIL</span>'
            rows_html += f"<tr><td>{criterion}</td><td>{icon}</td></tr>"

        all_ok = all(ver.values()) if ver else False
        summary_color = GREEN_COL if all_ok else RED_COL
        summary_text  = "ALL CRITERIA MET" if all_ok else "SOME CRITERIA NOT MET"
        rows_html += (
            f'<tr><td style="font-weight:700">Overall</td>'
            f'<td style="color:{summary_color}; font-weight:700">{summary_text}</td></tr>'
        )
        st.markdown(
            f'<table class="sv-table"><tr><th>Criterion</th><th>Status</th></tr>'
            f'{rows_html}</table>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)

        # ── Charts ────────────────────────────────────────────────────────────
        history_path = "results/history.json"
        cm_path      = "results/confusion_matrix_test.png"

        ch1, ch2 = st.columns(2)

        # Confusion matrix
        if os.path.exists(cm_path):
            ch1.image(cm_path, use_column_width=True, caption="Test Confusion Matrix")
        elif "confusion_matrix" in tm:
            cm_arr = np.array(tm["confusion_matrix"])
            ch1.pyplot(fig_confusion(cm_arr), use_container_width=True)
            plt.close()

        # ROC curve from saved metrics (if fpr/tpr stored, else skip)
        roc_path = "results/roc_det_curves.png"
        if os.path.exists(roc_path):
            ch2.image(roc_path, use_column_width=True, caption="ROC & DET Curves")

        # Training curves
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
            fig_t = fig_training(history)
            st.pyplot(fig_t, use_container_width=True)
            plt.close()
        elif os.path.exists("results/training_curves.png"):
            st.image("results/training_curves.png",
                     caption="Training History", use_column_width=True)

        # Sample spectrograms
        if os.path.exists("results/sample_spectrograms.png"):
            st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)
            st.image("results/sample_spectrograms.png",
                     caption="Sample Training Spectrograms", use_column_width=True)

        # ── Classification report ──────────────────────────────────────────────
        clf_report = tm.get("classification_report")
        if clf_report:
            st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="font-family:JetBrains Mono,monospace; font-size:0.7rem;'
                ' color:#00D4FF; letter-spacing:0.1em; text-transform:uppercase;'
                ' margin-bottom:0.6rem">Classification Report</div>',
                unsafe_allow_html=True,
            )
            report_rows = ""
            for cls_name in ["Real", "Fake", "macro avg", "weighted avg"]:
                key = {"Real":"0","Fake":"1"}.get(cls_name, cls_name)
                row = clf_report.get(key) or clf_report.get(cls_name)
                if row:
                    report_rows += (
                        f"<tr><td>{cls_name}</td>"
                        f"<td>{row.get('precision',0):.4f}</td>"
                        f"<td>{row.get('recall',0):.4f}</td>"
                        f"<td>{row.get('f1-score',0):.4f}</td>"
                        f"<td>{row.get('support','')}</td></tr>"
                    )
            st.markdown(
                f'<table class="sv-table">'
                f'<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>'
                f'{report_rows}</table>',
                unsafe_allow_html=True,
            )
