"""STEP 0 -- smoke test.

Trains ViT and CNN for 1 epoch each on the real pipeline and exercises EVERY
plot function so that bugs surface here instead of inside a 30-epoch run.
Outputs go to res/_smoke/ so they don't collide with the real figures.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, LR, WEIGHT_DECAY_VIT,
                    WEIGHT_DECAY_CNN, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params, human_params, env_info
from data import get_dataloaders, figure_dataset_samples, figure_patch_split
from models import build_vit, build_cnn
from engine import train_model
from attention import attention_rollout
from common import gather_test
import plots

SMOKE = os.path.join(RES_DIR, "_smoke")
os.makedirs(SMOKE, exist_ok=True)


def main():
    set_seed()
    device = get_device()
    print("ENV:", env_info())

    train_loader, val_loader, test_loader = get_dataloaders(augment=False)
    print(f"loaders ok: {len(train_loader.dataset)} train / "
          f"{len(val_loader.dataset)} val / {len(test_loader.dataset)} test")

    # data figures
    figure_dataset_samples(os.path.join(SMOKE, "fig01.png"))
    figure_patch_split(os.path.join(SMOKE, "fig02.png"), patch_size=4)
    print("Fig 1, 2 ok")

    # ViT 1 epoch
    vit = build_vit(VIT_BASELINE)
    print("ViT params:", human_params(count_params(vit)))
    h_vit = train_model(vit, train_loader, val_loader, device, epochs=1, lr=LR,
                        weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                        csv_path=os.path.join(LOG_DIR, "_smoke_vit.csv"), name="smoke-vit")

    # CNN 1 epoch
    cnn = build_cnn()
    print("CNN params:", human_params(count_params(cnn)))
    h_cnn = train_model(cnn, train_loader, val_loader, device, epochs=1, lr=LR,
                        weight_decay=WEIGHT_DECAY_CNN, warmup_epochs=WARMUP_EPOCHS,
                        csv_path=os.path.join(LOG_DIR, "_smoke_cnn.csv"), name="smoke-cnn")

    # all plot functions
    plots.learning_curve(h_vit, os.path.join(SMOKE, "fig03.png"), 3, "ViT (smoke)")
    plots.learning_curve(h_cnn, os.path.join(SMOKE, "fig04.png"), 4, "CNN (smoke)")

    images, labels, preds, acc = gather_test(vit, test_loader, device)
    print("ViT smoke test acc:", acc)
    plots.confusion(labels, preds, os.path.join(SMOKE, "fig08.png"), 8, "ViT confusion (smoke)")
    plots.correct_wrong_examples(images, labels, preds, os.path.join(SMOKE, "fig09.png"), 9)

    # attention rollout on a few samples
    panels = []
    for idx in [0, 1, 2, 3]:
        mask = attention_rollout(vit, images[idx], device)
        panels.append({"img": images[idx], "mask": mask,
                       "caption": f"pred {preds[idx]}/t {labels[idx]}"})
    plots.attention_overlay(panels, os.path.join(SMOKE, "fig09b.png"), 9, "attention (smoke)")

    # bar / scatter / curves smoke
    plots.bar(["a", "b", "c"], [0.1, 0.2, 0.3], os.path.join(SMOKE, "bar.png"), 6, "bar", "y")
    plots.grouped_bar(["a", "b"], {"x": [1, 2], "y": [2, 1]}, os.path.join(SMOKE, "gbar.png"), 5, "g", "y", fmt="{:.0f}")
    plots.scatter_labeled([1, 2], [3, 4], ["p", "q"], os.path.join(SMOKE, "sc.png"), 7, "sc", "x", "y")
    plots.multi_curve({"vit": h_vit, "cnn": h_cnn}, os.path.join(SMOKE, "mc.png"), 6, "mc")
    plots.train_val_curves({"vit": h_vit, "cnn": h_cnn}, os.path.join(SMOKE, "tvc.png"), 7, "tvc")
    plots.confusion_compare([("vit", labels, preds)], os.path.join(SMOKE, "cc.png"), 5)

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
