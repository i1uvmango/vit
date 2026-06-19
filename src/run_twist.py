"""STEP 5 -- Modified ViT twist: Hybrid CNN+ViT (conv stem).

Trains HybridViT under IDENTICAL conditions to the ViT baseline (same epochs,
lr, weight decay, no augmentation, same seed, same 64-token grid, params matched
to within <1%). Compares against the stored baseline so the only varying factor
is the tokenizer (conv stem vs patchify), isolating the locality-bias effect.

Outputs:
  Figure 10   twist evidence: test-acc bar (ViT/Hybrid/CNN), val-accuracy curve,
              train-val gap bar
  Figure 10b  attention rollout comparison (baseline ViT vs Hybrid, same images)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import matplotlib.pyplot as plt

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, CKPT_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WARMUP_EPOCHS, CIFAR_CLASSES)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit, build_hybrid
from engine import train_model, total_train_time
from attention import attention_rollout
from common import gather_test, save_results, load_results
import plots

R = lambda f: os.path.join(RES_DIR, f)


def figure10_evidence(base, hyb, save_path):
    """Combined twist-evidence figure: acc bar / val curve / gap bar."""
    vit, cnn = base["vit"], base["cnn"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) test accuracy bar
    names = ["ViT\nbaseline", "Hybrid\n(conv stem)", "CNN\n(ref)"]
    accs = [vit["test_acc"], hyb["test_acc"], cnn["test_acc"]]
    colors = ["tab:blue", "tab:purple", "tab:orange"]
    bars = ax[0].bar(names, accs, color=colors)
    for b, v in zip(bars, accs):
        ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
    ax[0].set_ylabel("test accuracy")
    ax[0].set_title("(a) test accuracy\n(params matched: ViT 3.20M vs Hybrid 3.22M)")
    ax[0].set_ylim(0, 1)

    # (b) validation accuracy curve
    ax[1].plot(vit["history"]["epoch"], vit["history"]["val_acc"], "-o", ms=3,
               label="ViT baseline", color="tab:blue")
    ax[1].plot(hyb["history"]["epoch"], hyb["history"]["val_acc"], "-o", ms=3,
               label="Hybrid", color="tab:purple")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val accuracy")
    ax[1].set_title("(b) validation accuracy curve"); ax[1].legend(); ax[1].grid(True)

    # (c) train-val gap bar
    vit_gap = vit["final_train_acc"] - vit["final_val_acc"]
    hyb_gap = hyb["final_train_acc"] - hyb["final_val_acc"]
    bars = ax[2].bar(["ViT baseline", "Hybrid"], [vit_gap, hyb_gap],
                     color=["tab:blue", "tab:purple"])
    for b, v in zip(bars, [vit_gap, hyb_gap]):
        ax[2].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
    ax[2].set_ylabel("train_acc - val_acc"); ax[2].set_title("(c) overfitting gap")

    fig.suptitle("Figure 10. Twist evidence -- Hybrid CNN+ViT vs ViT baseline", fontsize=13)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)
    base = load_results("baselines")

    # ---- train Hybrid (identical conditions to ViT baseline) ----
    set_seed()
    hybrid = build_hybrid(VIT_BASELINE)
    params = count_params(hybrid)
    print(f"Hybrid params: {params:,} (baseline ViT {base['vit']['params']:,})")
    h = train_model(hybrid, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                    weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                    csv_path=os.path.join(LOG_DIR, "twist_hybrid.csv"), name="Hybrid")
    torch.save(hybrid.state_dict(), os.path.join(CKPT_DIR, "hybrid.pt"))
    h_img, h_lab, h_pred, h_acc = gather_test(hybrid, test_loader, device)
    print(f"Hybrid test acc: {h_acc:.4f}")

    hyb = {"params": params, "test_acc": h_acc,
           "final_train_acc": h["train_acc"][-1], "final_val_acc": h["val_acc"][-1],
           "train_time_sec": total_train_time(h), "history": h}

    # ---- Figure 10 evidence ----
    figure10_evidence(base, hyb, R("fig10_twist.png"))

    # ---- Figure 10b attention comparison (baseline ViT vs Hybrid, same images) ----
    vit = build_vit(VIT_BASELINE)
    vit.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vit_baseline.pt"), map_location=device))
    vit.to(device)

    # choose images where baseline ViT was wrong (to see if locality fixes focus)
    _, v_lab, v_pred, _ = gather_test(vit, test_loader, device)
    wrong = np.where(v_pred != v_lab)[0][:6]
    imgs = [h_img[i] for i in wrong]
    caps = [f"true {CIFAR_CLASSES[v_lab[i]]}" for i in wrong]
    masks_vit = [attention_rollout(vit, h_img[i], device) for i in wrong]
    masks_hyb = [attention_rollout(hybrid, h_img[i], device) for i in wrong]
    plots.attention_compare(imgs, {"ViT baseline": masks_vit, "Hybrid": masks_hyb},
                            caps, R("fig10b_attention_compare.png"), 10,
                            "Attention rollout: ViT baseline vs Hybrid (baseline-wrong samples)")

    save_results("twist", {"hybrid": hyb,
                           "baseline_vit": {k: base["vit"][k] for k in
                                            ("params", "test_acc", "final_train_acc", "final_val_acc", "train_time_sec")},
                           "config": VIT_BASELINE})
    print("TWIST DONE",
          f"| Hybrid test {h_acc:.4f} (ViT {base['vit']['test_acc']:.4f}, CNN {base['cnn']['test_acc']:.4f})",
          f"| Hybrid gap {hyb['final_train_acc']-hyb['final_val_acc']:.4f} (ViT {base['vit']['final_train_acc']-base['vit']['final_val_acc']:.4f})")


if __name__ == "__main__":
    main()
