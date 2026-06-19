"""STEP 6 -- Augmentation ablation (2x2).

Isolates whether the Hybrid conv-stem effect changes once overfitting is
controlled by augmentation. Four cells:

              No Aug                 + Aug
  ViT      reused (baselines.json)   trained here  (B)
  Hybrid   reused (twist.json)       trained here  (C)

Only B and C are trained. The two No-Aug cells are reused verbatim from the
saved result JSONs so all four cells share identical conditions except the one
varying factor (train augmentation). Everything else -- architecture, params,
token count, optimizer, epochs(30), seed(42), split -- is identical.

Emits Figure 11a..f.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, CKPT_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WARMUP_EPOCHS, AUGMENT_OPS, CIFAR_CLASSES)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit, build_hybrid
from engine import train_model, total_train_time
from common import gather_test, save_results, load_results
import plots

R = lambda f: os.path.join(RES_DIR, f)


def gap(d):
    return d["final_train_acc"] - d["final_val_acc"]


def train_aug(build_fn, name, csv):
    """Train a model WITH augmentation under identical baseline conditions."""
    set_seed()
    model = build_fn(VIT_BASELINE)
    train_loader, val_loader, test_loader = get_dataloaders(augment=True)  # train-only aug
    print(f"=== {name} | params={count_params(model):,} | aug='{AUGMENT_OPS}' ===")
    h = train_model(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                    weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                    csv_path=os.path.join(LOG_DIR, csv), name=name)
    img, lab, pred, acc = gather_test(model, test_loader, device)
    cell = {"params": count_params(model), "test_acc": acc,
            "final_train_acc": h["train_acc"][-1], "final_val_acc": h["val_acc"][-1],
            "train_time_sec": total_train_time(h), "history": h}
    return model, cell, (lab, pred)


def main():
    global device
    device = get_device()

    # ---- reuse the two No-Aug cells (NO retraining) ----
    base = load_results("baselines")
    tw = load_results("twist")
    vit_na = base["vit"]                      # ViT no-aug  (A)
    hyb_na = tw["hybrid"]                      # Hybrid no-aug
    cnn = base["cnn"]
    print(f"[reuse] ViT no-aug   test={vit_na['test_acc']:.4f} gap={gap(vit_na):.4f}")
    print(f"[reuse] Hybrid no-aug test={hyb_na['test_acc']:.4f} gap={gap(hyb_na):.4f}")

    # ---- train the two +Aug cells (B, C) ----
    vit_aug_model, vit_aug, vit_aug_pl = train_aug(build_vit, "ViT+Aug", "abl_vit_aug.csv")
    print(f"ViT+Aug test={vit_aug['test_acc']:.4f} gap={gap(vit_aug):.4f}")
    torch.save(vit_aug_model.state_dict(), os.path.join(CKPT_DIR, "vit_aug.pt"))

    hyb_aug_model, hyb_aug, hyb_aug_pl = train_aug(build_hybrid, "Hybrid+Aug", "abl_hybrid_aug.csv")
    print(f"Hybrid+Aug test={hyb_aug['test_acc']:.4f} gap={gap(hyb_aug):.4f}")
    torch.save(hyb_aug_model.state_dict(), os.path.join(CKPT_DIR, "hybrid_aug.pt"))

    # ---- conv-stem deltas (H5 core) ----
    d_noaug = hyb_na["test_acc"] - vit_na["test_acc"]
    d_aug = hyb_aug["test_acc"] - vit_aug["test_acc"]
    print(f"Delta_noaug={d_noaug:+.4f}  Delta_aug={d_aug:+.4f}  "
          f"({'H5 supported' if d_aug > d_noaug else 'H5 not supported'})")

    # ================= Figures 11a..f =================
    # 11a accuracy 2x2 grouped bar (+ CNN dashed reference)
    plots.grouped_bar(
        ["No Aug", "+Aug"],
        {"ViT": [vit_na["test_acc"], vit_aug["test_acc"]],
         "Hybrid": [hyb_na["test_acc"], hyb_aug["test_acc"]]},
        R("fig11a_ablation_acc.png"), 11,
        "Augmentation ablation -- test accuracy (2x2)", "test accuracy",
        ref=cnn["test_acc"], ref_label=f"CNN ref {cnn['test_acc']:.3f}")

    # 11b learning curves: +Aug solid, no-aug faint reference
    plots.ablation_curves(
        {"ViT +Aug": vit_aug["history"], "Hybrid +Aug": hyb_aug["history"],
         "ViT no-aug": vit_na["history"], "Hybrid no-aug": hyb_na["history"]},
        {"ViT +Aug": dict(color="tab:blue", lw=2),
         "Hybrid +Aug": dict(color="tab:purple", lw=2),
         "ViT no-aug": dict(color="tab:blue", lw=1.2, ls="--", alpha=0.4),
         "Hybrid no-aug": dict(color="tab:purple", lw=1.2, ls="--", alpha=0.4)},
        R("fig11b_ablation_curves.png"), 11,
        "Augmentation ablation -- learning curves (+Aug solid, no-aug dashed)")

    # 11c train-val gap 2x2 grouped bar
    plots.grouped_bar(
        ["No Aug", "+Aug"],
        {"ViT": [gap(vit_na), gap(vit_aug)], "Hybrid": [gap(hyb_na), gap(hyb_aug)]},
        R("fig11c_ablation_gap.png"), 11,
        "Augmentation ablation -- train-val gap (2x2)", "train_acc - val_acc")

    # 11d training time 2x2 grouped bar
    plots.grouped_bar(
        ["No Aug", "+Aug"],
        {"ViT": [vit_na["train_time_sec"], vit_aug["train_time_sec"]],
         "Hybrid": [hyb_na["train_time_sec"], hyb_aug["train_time_sec"]]},
        R("fig11d_ablation_time.png"), 11,
        "Augmentation ablation -- training time", "seconds", fmt="{:.0f}s")

    # 11e confusion matrix of the best cell
    cells = {"ViT no-aug": vit_na["test_acc"], "ViT +Aug": vit_aug["test_acc"],
             "Hybrid no-aug": hyb_na["test_acc"], "Hybrid +Aug": hyb_aug["test_acc"]}
    best = max(cells, key=cells.get)
    preds_lookup = {"ViT +Aug": vit_aug_pl, "Hybrid +Aug": hyb_aug_pl}
    if best in preds_lookup:
        lab, pred = preds_lookup[best]
    else:  # a no-aug cell is best -> reload its checkpoint
        _, _, test_loader = get_dataloaders(augment=False)
        ck = "vit_baseline.pt" if best.startswith("ViT") else "hybrid.pt"
        m = (build_vit if best.startswith("ViT") else build_hybrid)(VIT_BASELINE)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, ck), map_location=device)); m.to(device)
        _, lab, pred, _ = gather_test(m, test_loader, device)
    plots.confusion(lab, pred, R("fig11e_ablation_confusion.png"), 11,
                    f"Confusion matrix -- best ablation cell ({best}, acc {cells[best]:.3f})")

    # 11f conv-stem delta comparison (H5)
    plots.delta_bar([("Delta_noaug", d_noaug), ("Delta_aug", d_aug)],
                    R("fig11f_convstem_delta.png"), 11,
                    "conv-stem effect: acc(Hybrid) - acc(ViT)", "accuracy difference")

    # ---- save ----
    save_results("ablation", {
        "vit_noaug": {k: vit_na[k] for k in ("params", "test_acc", "final_train_acc", "final_val_acc", "train_time_sec")},
        "hybrid_noaug": {k: hyb_na[k] for k in ("params", "test_acc", "final_train_acc", "final_val_acc", "train_time_sec")},
        "vit_aug": {k: vit_aug[k] for k in ("params", "test_acc", "final_train_acc", "final_val_acc", "train_time_sec")},
        "hybrid_aug": {k: hyb_aug[k] for k in ("params", "test_acc", "final_train_acc", "final_val_acc", "train_time_sec")},
        "cnn_ref": cnn["test_acc"],
        "delta_noaug": d_noaug, "delta_aug": d_aug,
        "best_cell": best, "augment_ops": AUGMENT_OPS,
    })
    print("ABLATION DONE | best:", best,
          f"| ViT {vit_na['test_acc']:.4f}->{vit_aug['test_acc']:.4f}",
          f"| Hybrid {hyb_na['test_acc']:.4f}->{hyb_aug['test_acc']:.4f}")


if __name__ == "__main__":
    main()
