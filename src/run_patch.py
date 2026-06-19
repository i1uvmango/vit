"""STEP 3 -- patch size comparison.

Trains the baseline ViT at patch sizes {2, 4, 8, 16} (everything else fixed) and
emits the patch-size table + Figures 6 / 6b / 6c / 6d.
patch=2 -> 256 tokens (slowest), 4 -> 64, 8 -> 16, 16 -> 4.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit
from engine import train_model, total_train_time
from common import gather_test, save_results
import plots

R = lambda f: os.path.join(RES_DIR, f)
PATCH_SIZES = [2, 4, 8, 16]


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)

    runs, histories = {}, {}
    for ps in PATCH_SIZES:
        set_seed()
        cfg = dict(VIT_BASELINE); cfg["patch_size"] = ps
        model = build_vit(cfg)
        ntok = model.num_tokens
        name = f"patch{ps}"
        print(f"=== {name} | tokens={ntok} | params={count_params(model):,} ===")
        h = train_model(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                        weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                        csv_path=os.path.join(LOG_DIR, f"{name}.csv"), name=name)
        _, _, _, test_acc = gather_test(model, test_loader, device)
        runs[ps] = {"tokens": ntok, "test_acc": test_acc,
                    "train_time_sec": total_train_time(h),
                    "params": count_params(model),
                    "final_train_acc": h["train_acc"][-1], "final_val_acc": h["val_acc"][-1]}
        histories[name] = h
        print(f"{name}: test_acc={test_acc:.4f} time={total_train_time(h):.0f}s")

    labels = PATCH_SIZES
    plots.bar(labels, [runs[p]["test_acc"] for p in labels], R("fig06_patch_acc.png"),
              6, "Patch size vs test accuracy", "test accuracy")
    plots.bar(labels, [runs[p]["train_time_sec"] for p in labels], R("fig06b_patch_time.png"),
              6, "Patch size vs training time", "seconds", fmt="{:.0f}s", color="tab:red")
    plots.bar(labels, [runs[p]["tokens"] for p in labels], R("fig06c_patch_tokens.png"),
              6, "Patch size vs token count", "tokens", fmt="{:.0f}", color="tab:green")
    plots.train_val_curves({f"patch{p}": histories[f"patch{p}"] for p in labels},
                           R("fig06d_patch_curves.png"), 6, "Patch size train/val accuracy")

    save_results("patch", {"runs": {str(k): v for k, v in runs.items()},
                           "histories": histories})
    print("PATCH DONE:", {p: round(runs[p]["test_acc"], 4) for p in labels})


if __name__ == "__main__":
    main()
