"""All figure generators. Every function saves a PNG into res/ and is the
single source of a Figure that appears in report.md.

Naming convention on disk (referenced from report.md as res/<file>):
  fig01_dataset_samples, fig02_patch_split,
  fig03_vit_curve, fig04_cnn_curve,
  fig05_cnn_vs_vit_acc, fig05b_confusion_compare, fig05c_param_bar, fig05d_time_bar,
  fig06_patch_acc, fig06b_patch_time, fig06c_patch_tokens, fig06d_patch_curves,
  fig07_param_vs_acc, fig07b_time_vs_acc, fig07c_gap_bar, fig07d_capacity_curves,
  fig08_confusion, fig09_correct_wrong, fig09b_attention, fig10_twist
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from config import CIFAR_CLASSES
from data import denormalize

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True})


# ---------------------------------------------------------------------------
# Learning curves (Figure 3 ViT, Figure 4 CNN)
# ---------------------------------------------------------------------------
def learning_curve(history, save_path, fig_no, model_name):
    ep = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(ep, history["train_loss"], "-o", ms=3, color="tab:red")
    axes[0].set_title("train loss"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")

    axes[1].plot(ep, history["val_acc"], "-o", ms=3, color="tab:blue", label="val")
    axes[1].set_title("validation accuracy"); axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy"); axes[1].legend()

    axes[2].plot(ep, history["train_acc"], "-o", ms=3, label="train", color="tab:green")
    axes[2].plot(ep, history["val_acc"], "-o", ms=3, label="val", color="tab:blue")
    axes[2].set_title("train vs val accuracy"); axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("accuracy"); axes[2].legend()

    fig.suptitle(f"Figure {fig_no}. {model_name} learning curve", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path); plt.close(fig)


# ---------------------------------------------------------------------------
# Confusion matrix (Figure 8, and reused for 5b)
# ---------------------------------------------------------------------------
def confusion(labels, preds, save_path, fig_no, title):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CIFAR_CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CIFAR_CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    ax.grid(False)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)
    return cm


def confusion_compare(cm_pairs, save_path, fig_no):
    """cm_pairs: list of (name, labels, preds). Side-by-side normalized CMs."""
    n = len(cm_pairs)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5.8))
    if n == 1:
        axes = [axes]
    for ax, (name, labels, preds) in zip(axes, cm_pairs):
        cm = confusion_matrix(labels, preds)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(CIFAR_CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(CIFAR_CLASSES, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(name); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Figure {fig_no}. Confusion matrix comparison", fontsize=13)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


# ---------------------------------------------------------------------------
# Correct / wrong example images (Figure 9)
# ---------------------------------------------------------------------------
def correct_wrong_examples(images, labels, preds, save_path, fig_no, n=8):
    correct_idx = np.where(preds == labels)[0]
    wrong_idx = np.where(preds != labels)[0]
    rng = np.random.RandomState(42)
    correct_idx = rng.choice(correct_idx, min(n, len(correct_idx)), replace=False)
    wrong_idx = rng.choice(wrong_idx, min(n, len(wrong_idx)), replace=False)

    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.6))
    for j, idx in enumerate(correct_idx):
        ax = axes[0, j]
        ax.imshow(denormalize(images[idx]).permute(1, 2, 0).numpy())
        ax.set_title(f"{CIFAR_CLASSES[labels[idx]]}", fontsize=8, color="green")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for j, idx in enumerate(wrong_idx):
        ax = axes[1, j]
        ax.imshow(denormalize(images[idx]).permute(1, 2, 0).numpy())
        ax.set_title(f"{CIFAR_CLASSES[preds[idx]]}\n(t:{CIFAR_CLASSES[labels[idx]]})",
                     fontsize=8, color="red")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0, 0].set_ylabel("correct", fontsize=11)
    axes[1, 0].set_ylabel("wrong", fontsize=11)
    fig.suptitle(f"Figure {fig_no}. Correct (top) vs wrong (bottom) predictions", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


# ---------------------------------------------------------------------------
# Attention rollout overlay (Figure 9b, and reused in Figure 10)
# ---------------------------------------------------------------------------
def attention_overlay(panels, save_path, fig_no, title):
    """panels: list of dicts {img(3,H,W tensor), mask(HxW), caption}."""
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.7, 3.8))
    if n == 1:
        axes = axes.reshape(2, 1)
    for j, p in enumerate(panels):
        rgb = denormalize(p["img"]).permute(1, 2, 0).numpy()
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(p["caption"], fontsize=8)
        axes[1, j].imshow(rgb)
        axes[1, j].imshow(p["mask"], cmap="jet", alpha=0.5)
        for r in range(2):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([]); axes[r, j].grid(False)
    axes[0, 0].set_ylabel("input", fontsize=10)
    axes[1, 0].set_ylabel("rollout", fontsize=10)
    fig.suptitle(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


# ---------------------------------------------------------------------------
# Generic bar / scatter helpers (Figures 5x, 6x, 7x)
# ---------------------------------------------------------------------------
def bar(labels, values, save_path, fig_no, title, ylabel, fmt="{:.3f}", color="tab:blue"):
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.1), 4.2))
    bars = ax.bar([str(l) for l in labels], values, color=color)
    ax.set_ylabel(ylabel); ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def grouped_bar(labels, series, save_path, fig_no, title, ylabel, fmt="{:.3f}",
                ref=None, ref_label=None):
    """series: dict name -> list of values aligned with labels.
    ref: optional horizontal reference line (e.g. CNN accuracy)."""
    x = np.arange(len(labels))
    k = len(series)
    w = 0.8 / k
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.6), 4.4))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (k - 1) / 2) * w, vals, w, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
    if ref is not None:
        ax.axhline(ref, ls="--", color="gray", lw=1.5, label=ref_label or f"ref={ref:.3f}")
    ax.set_xticks(x); ax.set_xticklabels([str(l) for l in labels])
    ax.set_ylabel(ylabel); ax.legend()
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def delta_bar(deltas, save_path, fig_no, title, ylabel):
    """deltas: list of (label, value). Bars around a 0 line (for conv-stem Δ)."""
    labels = [d[0] for d in deltas]
    vals = [d[1] for d in deltas]
    colors = ["tab:red" if v <= 0 else "tab:green" for v in vals]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(0, color="black", lw=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.4f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    pad = max(abs(min(vals)), abs(max(vals))) * 0.4 + 1e-3
    ax.set_ylim(min(vals + [0]) - pad, max(vals + [0]) + pad)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def distill_acc_bar(no_kd, kd, cnn_teacher, hybrid, save_path, fig_no, title):
    """Figure 12a: ViT(no-KD) vs ViT+DeiT-KD vs Hybrid(faint), CNN teacher = dashed ref."""
    labels = ["ViT\n(no-KD)", "ViT+DeiT-KD", "Hybrid\n(structure, §7.1)"]
    vals = [no_kd, kd, hybrid]
    colors = ["tab:blue", "tab:green", "tab:purple"]
    alphas = [1.0, 1.0, 0.4]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(labels, vals, color=colors)
    for b, a, v in zip(bars, alphas, vals):
        b.set_alpha(a)
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(cnn_teacher, ls="--", color="tab:orange", lw=1.6, label=f"CNN teacher {cnn_teacher:.3f}")
    ax.set_ylim(0, 1.0); ax.set_ylabel("test accuracy"); ax.legend(loc="lower right")
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def ablation_curves(histories, styles, save_path, fig_no, title):
    """Two panels (train loss / val acc). histories & styles keyed by name;
    styles[name] is a dict of matplotlib line kwargs (use alpha/ls for faint refs)."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        st = styles.get(name, {})
        ax[0].plot(h["epoch"], h["train_loss"], label=name, **st)
        ax[1].plot(h["epoch"], h["val_acc"], label=name, **st)
    ax[0].set_title("train loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(fontsize=8)
    ax[1].set_title("validation accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend(fontsize=8)
    fig.suptitle(f"Figure {fig_no}. {title}", fontsize=13)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def scatter_labeled(xs, ys, names, save_path, fig_no, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(xs, ys, s=70, color="tab:purple", zorder=3)
    for xv, yv, nm in zip(xs, ys, names):
        ax.annotate(nm, (xv, yv), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def multi_curve(histories, save_path, fig_no, title, key="val_acc", ylabel="val accuracy"):
    """histories: dict name -> history dict. Overlays one curve per run."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, h in histories.items():
        ax.plot(h["epoch"], h[key], "-o", ms=2.5, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel(ylabel); ax.legend(fontsize=8)
    ax.set_title(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def attention_compare(imgs, masks_by_model, captions, save_path, fig_no, title):
    """Compare attention rollout of several models on the SAME images.
    masks_by_model: dict model_name -> list of (HxW) masks aligned with imgs."""
    models = list(masks_by_model)
    n = len(imgs)
    rows = 1 + len(models)
    fig, axes = plt.subplots(rows, n, figsize=(n * 1.7, rows * 1.9))
    if n == 1:
        axes = axes.reshape(rows, 1)
    for j in range(n):
        rgb = denormalize(imgs[j]).permute(1, 2, 0).numpy()
        axes[0, j].imshow(rgb); axes[0, j].set_title(captions[j], fontsize=8)
        for r, mname in enumerate(models, start=1):
            axes[r, j].imshow(rgb)
            axes[r, j].imshow(masks_by_model[mname][j], cmap="jet", alpha=0.5)
        for r in range(rows):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([]); axes[r, j].grid(False)
    axes[0, 0].set_ylabel("input", fontsize=10)
    for r, mname in enumerate(models, start=1):
        axes[r, 0].set_ylabel(mname, fontsize=10)
    fig.suptitle(f"Figure {fig_no}. {title}", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def head_sweep(heads, accs, gaps, save_path, fig_no, title):
    """Figure 7e: attention-head sweep at fixed depth/embed (param-neutral).
    Two panels: heads vs test accuracy, heads vs train-val gap. Even categorical
    spacing; xticks annotate head_dim (= embed_dim / heads)."""
    x = np.arange(len(heads))
    embed = 256
    xlabels = [f"{h}\n(head_dim {embed // h})" for h in heads]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

    ax[0].plot(x, accs, "-o", color="tab:purple", ms=8, lw=2)
    for xi, a in zip(x, accs):
        ax[0].text(xi, a, f"{a:.4f}", ha="center", va="bottom", fontsize=9)
    ax[0].set_xticks(x); ax[0].set_xticklabels(xlabels)
    ax[0].set_xlabel("num heads"); ax[0].set_ylabel("test accuracy")
    ax[0].set_title("(left) heads vs test accuracy")

    ax[1].plot(x, gaps, "-o", color="tab:red", ms=8, lw=2)
    for xi, g in zip(x, gaps):
        ax[1].text(xi, g, f"{g:.3f}", ha="center", va="bottom", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xticklabels(xlabels)
    ax[1].set_xlabel("num heads"); ax[1].set_ylabel("train_acc - val_acc")
    ax[1].set_title("(right) heads vs train-val gap")

    fig.suptitle(f"Figure {fig_no}. {title}", fontsize=13)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def train_val_curves(histories, save_path, fig_no, title):
    """One panel per run: train vs val accuracy (for patch / capacity curves)."""
    n = len(histories)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (name, h) in enumerate(histories.items()):
        ax = axes[i // cols][i % cols]
        ax.axis("on")
        ax.plot(h["epoch"], h["train_acc"], "-", label="train", color="tab:green")
        ax.plot(h["epoch"], h["val_acc"], "-", label="val", color="tab:blue")
        ax.set_title(name, fontsize=9); ax.set_xlabel("epoch"); ax.set_ylabel("acc")
        ax.legend(fontsize=7)
    fig.suptitle(f"Figure {fig_no}. {title}", fontsize=13)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)
