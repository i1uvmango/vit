"""STEP 1 + STEP 2 -- ViT & CNN baselines and their comparison.

Trains the ViT baseline and the CNN/ResNet baseline (30 epochs each), then emits
  Figure 3  ViT learning curve
  Figure 4  CNN learning curve
  Figure 8  ViT confusion matrix
  Figure 9  ViT correct/wrong examples
  Figure 9b ViT attention rollout on correct & wrong samples
  Figure 5  CNN vs ViT test accuracy bar
  Figure 5b CNN vs ViT confusion matrices
  Figure 5c CNN vs ViT parameter count bar
  Figure 5d CNN vs ViT training time bar
Checkpoints and a results JSON are saved for the report / later steps.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from config import (VIT_BASELINE, RES_DIR, LOG_DIR, CKPT_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WEIGHT_DECAY_CNN, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params, env_info
from data import get_dataloaders, figure_dataset_samples, figure_patch_split
from models import build_vit, build_cnn
from engine import train_model, total_train_time
from attention import attention_rollout
from common import gather_test, save_results
import plots

R = lambda f: os.path.join(RES_DIR, f)


def main():
    set_seed()
    device = get_device()
    print("ENV:", env_info())
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)

    # data figures (Fig 1, 2)
    figure_dataset_samples(R("fig01_dataset_samples.png"))
    figure_patch_split(R("fig02_patch_split.png"), patch_size=4)

    # ---------------- ViT baseline ----------------
    set_seed()
    vit = build_vit(VIT_BASELINE)
    vit_params = count_params(vit)
    print(f"ViT params: {vit_params:,}")
    h_vit = train_model(vit, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                        weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                        csv_path=os.path.join(LOG_DIR, "baseline_vit.csv"), name="ViT")
    torch.save(vit.state_dict(), os.path.join(CKPT_DIR, "vit_baseline.pt"))
    vit_img, vit_lab, vit_pred, vit_test_acc = gather_test(vit, test_loader, device)
    print(f"ViT test acc: {vit_test_acc:.4f}")

    # ---------------- CNN baseline ----------------
    set_seed()
    cnn = build_cnn()
    cnn_params = count_params(cnn)
    print(f"CNN params: {cnn_params:,}")
    h_cnn = train_model(cnn, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                        weight_decay=WEIGHT_DECAY_CNN, warmup_epochs=WARMUP_EPOCHS,
                        csv_path=os.path.join(LOG_DIR, "baseline_cnn.csv"), name="CNN")
    torch.save(cnn.state_dict(), os.path.join(CKPT_DIR, "cnn_baseline.pt"))
    cnn_img, cnn_lab, cnn_pred, cnn_test_acc = gather_test(cnn, test_loader, device)
    print(f"CNN test acc: {cnn_test_acc:.4f}")

    # ---------------- Figures ----------------
    plots.learning_curve(h_vit, R("fig03_vit_curve.png"), 3, "ViT baseline")
    plots.learning_curve(h_cnn, R("fig04_cnn_curve.png"), 4, "CNN baseline")
    plots.confusion(vit_lab, vit_pred, R("fig08_confusion.png"), 8, "ViT baseline confusion matrix")
    plots.correct_wrong_examples(vit_img, vit_lab, vit_pred, R("fig09_correct_wrong.png"), 9)

    # attention rollout: 4 correct + 4 wrong samples
    correct_idx = np.where(vit_pred == vit_lab)[0][:4]
    wrong_idx = np.where(vit_pred != vit_lab)[0][:4]
    from config import CIFAR_CLASSES
    panels = []
    for idx in list(correct_idx) + list(wrong_idx):
        mask = attention_rollout(vit, vit_img[idx], device)
        tag = "OK" if vit_pred[idx] == vit_lab[idx] else "X"
        panels.append({"img": vit_img[idx], "mask": mask,
                       "caption": f"{tag} {CIFAR_CLASSES[vit_pred[idx]]}"})
    plots.attention_overlay(panels, R("fig09b_attention.png"), 9,
                            "ViT attention rollout (left 4 correct / right 4 wrong)")

    # CNN vs ViT comparison (Fig 5x)
    plots.bar(["CNN", "ViT"], [cnn_test_acc, vit_test_acc], R("fig05_cnn_vs_vit_acc.png"),
              5, "CNN vs ViT test accuracy", "test accuracy", color=["tab:orange", "tab:blue"])
    plots.confusion_compare([("CNN", cnn_lab, cnn_pred), ("ViT", vit_lab, vit_pred)],
                            R("fig05b_confusion_compare.png"), 5)
    plots.bar(["CNN", "ViT"], [cnn_params, vit_params], R("fig05c_param_bar.png"),
              5, "CNN vs ViT parameter count", "parameters", fmt="{:,.0f}",
              color=["tab:orange", "tab:blue"])
    plots.bar(["CNN", "ViT"], [total_train_time(h_cnn), total_train_time(h_vit)],
              R("fig05d_time_bar.png"), 5, "CNN vs ViT total training time",
              "seconds", fmt="{:.0f}s", color=["tab:orange", "tab:blue"])

    # ---------------- results JSON ----------------
    save_results("baselines", {
        "vit": {"params": vit_params, "test_acc": vit_test_acc,
                "final_train_acc": h_vit["train_acc"][-1], "final_val_acc": h_vit["val_acc"][-1],
                "train_time_sec": total_train_time(h_vit), "history": h_vit},
        "cnn": {"params": cnn_params, "test_acc": cnn_test_acc,
                "final_train_acc": h_cnn["train_acc"][-1], "final_val_acc": h_cnn["val_acc"][-1],
                "train_time_sec": total_train_time(h_cnn), "history": h_cnn},
        "config": {"vit": VIT_BASELINE, "epochs": EPOCHS, "lr": LR},
    })
    print("BASELINES DONE",
          f"| ViT test {vit_test_acc:.4f} train {h_vit['train_acc'][-1]:.4f} val {h_vit['val_acc'][-1]:.4f}",
          f"| CNN test {cnn_test_acc:.4f} train {h_cnn['train_acc'][-1]:.4f} val {h_cnn['val_acc'][-1]:.4f}")


if __name__ == "__main__":
    main()
