"""STEP 4b -- attention-head sweep (extends Experiment 3 / capacity).

At fixed depth=6, embed=256 (the baseline capacity point), vary heads in {4,8,16}
(head_dim 64/32/16). head count does NOT change parameter count (qkv/proj are
Linear(dim, *) regardless of the head split), so this isolates a *capacity-
neutral* structural change -- complementary to the depth/embed sweep where params
DO change.

heads=8 == the stored d6_e256 capacity run -> reused (no retraining).
Only heads=4 and heads=16 are trained. Emits Figure 7e.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit
from engine import train_model, total_train_time
from common import gather_test, save_results, load_results
import plots

R = lambda f: os.path.join(RES_DIR, f)
HEADS = [4, 8, 16]


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)

    # reuse heads=8 (== d6_e256 capacity run)
    cap = load_results("capacity")["runs"]["d6_e256"]
    reused = {"heads": 8, "params": cap["params"], "test_acc": cap["test_acc"],
              "train_val_gap": cap["train_val_gap"], "train_time_sec": cap["train_time_sec"]}
    print(f"[reuse] heads=8 (d6_e256): test={reused['test_acc']:.4f} "
          f"gap={reused['train_val_gap']:.4f} params={reused['params']:,}")

    runs = {8: reused}
    for h in (4, 16):
        set_seed()
        cfg = dict(VIT_BASELINE)        # d6 / e256 baseline, override heads only
        cfg["num_heads"] = h
        model = build_vit(cfg)
        params = count_params(model)
        name = f"d6_e256_h{h}"
        print(f"=== {name} | heads={h} head_dim={256//h} | params={params:,} ===")
        hist = train_model(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                           weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                           csv_path=os.path.join(LOG_DIR, f"head_{name}.csv"), name=name)
        _, _, _, test_acc = gather_test(model, test_loader, device)
        gap = hist["train_acc"][-1] - hist["val_acc"][-1]
        runs[h] = {"heads": h, "params": params, "test_acc": test_acc,
                   "train_val_gap": gap, "train_time_sec": total_train_time(hist)}
        print(f"{name}: test={test_acc:.4f} gap={gap:.4f} params={params:,}")

    order = [4, 8, 16]
    plots.head_sweep(order,
                     [runs[h]["test_acc"] for h in order],
                     [runs[h]["train_val_gap"] for h in order],
                     R("fig07e_head_sweep.png"), "7e",
                     "Attention-head sweep at d6/e256 (param-neutral)")

    save_results("headsweep", {"base": "d6_e256", "runs": {str(h): runs[h] for h in order}})
    same = len({runs[h]["params"] for h in order}) == 1
    print("HEADSWEEP DONE | params identical across heads:", same,
          "|", {h: round(runs[h]["test_acc"], 4) for h in order})


if __name__ == "__main__":
    main()
