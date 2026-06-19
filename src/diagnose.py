"""Checkpoint diagnostics: read the result JSONs + checkpoints and print the
numbers needed to recommend a twist (convergence, gaps, confused class pairs,
per-class accuracy, attention focus)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from config import VIT_BASELINE, CKPT_DIR, CIFAR_CLASSES
from utils import get_device
from data import get_dataloaders
from models import build_vit, build_cnn
from common import gather_test, load_results
from attention import attention_rollout


def conv_epoch(val_acc, tol=0.01):
    final = val_acc[-1]
    for i, v in enumerate(val_acc):
        if v >= final - tol:
            return i + 1
    return len(val_acc)


def top_confused(labels, preds, k=5):
    cm = confusion_matrix(labels, preds)
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = []
    for _ in range(k):
        i, j = np.unravel_index(off.argmax(), off.shape)
        pairs.append((CIFAR_CLASSES[i], CIFAR_CLASSES[j], int(off[i, j])))
        off[i, j] = 0
    per_class = cm.diagonal() / cm.sum(1)
    return pairs, per_class


def main():
    device = get_device()
    _, _, test_loader = get_dataloaders(augment=False)

    base = load_results("baselines")
    patch = load_results("patch")
    cap = load_results("capacity")

    print("="*70)
    print("BASELINES")
    for m in ("vit", "cnn"):
        d = base[m]
        h = d["history"]
        print(f"  {m.upper()}: test={d['test_acc']:.4f} train={d['final_train_acc']:.4f} "
              f"val={d['final_val_acc']:.4f} gap={d['final_train_acc']-d['final_val_acc']:.4f} "
              f"params={d['params']:,} time={d['train_time_sec']:.0f}s conv@ep{conv_epoch(h['val_acc'])}")

    # confused pairs from checkpoints
    vit = build_vit(VIT_BASELINE); vit.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vit_baseline.pt"), map_location=device)); vit.to(device)
    cnn = build_cnn(); cnn.load_state_dict(torch.load(os.path.join(CKPT_DIR, "cnn_baseline.pt"), map_location=device)); cnn.to(device)
    vimg, vlab, vpred, vacc = gather_test(vit, test_loader, device)
    cimg, clab, cpred, cacc = gather_test(cnn, test_loader, device)

    print("\nVIT top confused (true -> pred):")
    vpairs, vpc = top_confused(vlab, vpred)
    for a, b, n in vpairs:
        print(f"    {a:12s} -> {b:12s} : {n}")
    print("VIT per-class acc:", {CIFAR_CLASSES[i]: round(float(vpc[i]), 3) for i in range(10)})

    print("\nCNN top confused (true -> pred):")
    cpairs, cpc = top_confused(clab, cpred)
    for a, b, n in cpairs:
        print(f"    {a:12s} -> {b:12s} : {n}")
    print("CNN per-class acc:", {CIFAR_CLASSES[i]: round(float(cpc[i]), 3) for i in range(10)})

    # attention focus: ratio of mask mass in top-25% pixels (higher = more focused)
    foc = []
    for idx in range(20):
        m = attention_rollout(vit, vimg[idx], device).ravel()
        thr = np.quantile(m, 0.75)
        foc.append(m[m >= thr].sum() / m.sum())
    print(f"\nViT attention focus (top-25% mass, mean over 20): {np.mean(foc):.3f} "
          f"(0.25=uniform/scattered, ->1=focused)")

    print("\n" + "="*70)
    print("PATCH (token / test_acc / time):")
    for ps in ["2", "4", "8", "16"]:
        r = patch["runs"][ps]
        print(f"  patch{ps:>2}: tokens={r['tokens']:>4} test={r['test_acc']:.4f} time={r['train_time_sec']:.0f}s")

    print("\nCAPACITY (params / test_acc / gap):")
    for name, r in cap["runs"].items():
        print(f"  {name:9s}: params={r['params']:>9,} test={r['test_acc']:.4f} gap={r['train_val_gap']:.4f} time={r['train_time_sec']:.0f}s")


if __name__ == "__main__":
    main()
