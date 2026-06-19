"""STEP 4 -- model capacity comparison.

Two structural factors varied together: transformer depth {2,4,6} x embedding
dim {128,256} (6 runs), patch size fixed at the baseline 4. Emits Figures
7 / 7b / 7c / 7d.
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
DEPTHS = [2, 4, 6]
EMBEDS = [128, 256]


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)

    runs, histories = {}, {}
    for embed in EMBEDS:
        for depth in DEPTHS:
            set_seed()
            cfg = dict(VIT_BASELINE)
            cfg["embed_dim"] = embed
            cfg["depth"] = depth
            # keep heads valid: 256->8, 128->4 (head_dim stays 32)
            cfg["num_heads"] = 8 if embed == 256 else 4
            model = build_vit(cfg)
            name = f"d{depth}_e{embed}"
            params = count_params(model)
            print(f"=== {name} | params={params:,} ===")
            h = train_model(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                            weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                            csv_path=os.path.join(LOG_DIR, f"cap_{name}.csv"), name=name)
            _, _, _, test_acc = gather_test(model, test_loader, device)
            gap = h["train_acc"][-1] - h["val_acc"][-1]
            runs[name] = {"depth": depth, "embed": embed, "params": params,
                          "test_acc": test_acc, "train_time_sec": total_train_time(h),
                          "final_train_acc": h["train_acc"][-1],
                          "final_val_acc": h["val_acc"][-1], "train_val_gap": gap}
            histories[name] = h
            print(f"{name}: test_acc={test_acc:.4f} gap={gap:.4f}")

    names = list(runs.keys())
    plots.scatter_labeled([runs[n]["params"] for n in names],
                          [runs[n]["test_acc"] for n in names], names,
                          R("fig07_param_vs_acc.png"), 7,
                          "Parameter count vs test accuracy", "parameters", "test accuracy")
    plots.scatter_labeled([runs[n]["train_time_sec"] for n in names],
                          [runs[n]["test_acc"] for n in names], names,
                          R("fig07b_time_vs_acc.png"), 7,
                          "Training time vs test accuracy", "seconds", "test accuracy")
    plots.bar(names, [runs[n]["train_val_gap"] for n in names], R("fig07c_gap_bar.png"),
              7, "Train-val accuracy gap by capacity", "train_acc - val_acc",
              fmt="{:.3f}", color="tab:red")
    plots.multi_curve(histories, R("fig07d_capacity_curves.png"), 7,
                      "Capacity sweep: validation accuracy", key="val_acc")

    save_results("capacity", {"runs": runs, "histories": histories})
    print("CAPACITY DONE:", {n: round(runs[n]["test_acc"], 4) for n in names})


if __name__ == "__main__":
    main()
