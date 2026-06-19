"""STEP 7b -- KD with an AUGMENTED CNN teacher (fixes the no-aug KD failure).

§7.3 found hard KD gave ~0 gain because the no-aug teacher had train acc 1.0
-> its hard labels on the training images == the true labels -> no dark
knowledge. Two fixes were identified; this script applies fix #1 (augmentation):

  teacher = CNN trained WITH augmentation  (can't memorize -> train acc < 1.0,
            and on augmented crops its predictions differ from y_true)
  student = ViT + distillation token, trained WITH augmentation + KD

To isolate KD's marginal value, the reference is ViT+Aug WITHOUT KD (0.7923,
reused from the §7.2 ablation). Everything else (encoder, epochs 30, seed 42,
AdamW, lr, batch, bf16) identical; train uses crop+flip, val/test stay clean.

Emits Figure 13a (regime bar) and 13b (per-head: no-aug KD vs aug KD).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import matplotlib.pyplot as plt

from config import (VIT_BASELINE, KD, RES_DIR, LOG_DIR, CKPT_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WEIGHT_DECAY_CNN, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit, build_cnn
from engine import train_model, train_distill, total_train_time
from common import gather_test, save_results, load_results
import plots

R = lambda f: os.path.join(RES_DIR, f)


@torch.no_grad()
def eval_heads(model, loader, device):
    model.eval()
    cls_c = dist_c = avg_c = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cls_logits, dist_logits = model(x, return_pair=True)
        cls_c += (cls_logits.argmax(1).cpu() == y).sum().item()
        dist_c += (dist_logits.argmax(1).cpu() == y).sum().item()
        avg_c += ((cls_logits.softmax(-1) + dist_logits.softmax(-1)).argmax(1).cpu() == y).sum().item()
        total += y.size(0)
    return cls_c / total, dist_c / total, avg_c / total


def figure13a(no_aug, no_aug_kd, aug, aug_kd, teacher_acc, save_path):
    labels = ["ViT\n(no-aug)", "ViT+KD\n(no-aug)", "ViT+Aug\n(no KD)", "ViT+Aug\n+KD"]
    vals = [no_aug, no_aug_kd, aug, aug_kd]
    colors = ["tab:blue", "tab:cyan", "tab:green", "darkgreen"]
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(teacher_acc, ls="--", color="tab:orange", lw=1.6, label=f"CNN+Aug teacher {teacher_acc:.3f}")
    ax.set_ylim(0, 1.0); ax.set_ylabel("test accuracy"); ax.legend(loc="lower right")
    ax.set_title("Figure 13a. KD with augmented teacher (does KD help on top of aug?)", fontsize=12)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=True)  # train-only aug

    abl = load_results("ablation")
    dist = load_results("distill")
    vit_noaug = dist["vit_nokd"]["test_acc"]      # 0.6951
    vit_kd_noaug = dist["vit_kd"]["test_acc"]     # 0.6997
    vit_aug = abl["vit_aug"]["test_acc"]          # 0.7923 (no-KD reference)
    heads_noaug = (dist["vit_kd"]["cls_head_acc"], dist["vit_kd"]["distill_head_acc"], dist["vit_kd"]["avg_acc"])
    print(f"[reuse] ViT no-aug {vit_noaug:.4f} | ViT+KD no-aug {vit_kd_noaug:.4f} | ViT+Aug (no KD) {vit_aug:.4f}")

    # ---- 1) teacher: CNN + augmentation ----
    set_seed()
    teacher = build_cnn()
    th = train_model(teacher, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                     weight_decay=WEIGHT_DECAY_CNN, warmup_epochs=WARMUP_EPOCHS,
                     csv_path=os.path.join(LOG_DIR, "cnn_aug.csv"), name="CNN+Aug")
    torch.save(teacher.state_dict(), os.path.join(CKPT_DIR, "cnn_aug.pt"))
    _, _, _, cnn_aug_acc = gather_test(teacher, test_loader, device)
    cnn_aug_train = th["train_acc"][-1]
    print(f"CNN+Aug: test={cnn_aug_acc:.4f} final_train_acc={cnn_aug_train:.4f} "
          f"(no-aug CNN had train 1.0; aug broke memorization: {cnn_aug_train < 0.999})")

    # ---- 2) student: ViT + Aug + KD (teacher = CNN+Aug) ----
    set_seed()
    cfg = dict(VIT_BASELINE); cfg["distill_token"] = True
    student = build_vit(cfg)
    sh = train_distill(student, teacher, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                       weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                       csv_path=os.path.join(LOG_DIR, "distill_aug.csv"),
                       distill_alpha=KD["distill_alpha"], name="ViT+Aug+KD")
    torch.save(student.state_dict(), os.path.join(CKPT_DIR, "distill_aug_vit.pt"))
    img, lab, pred, kd_aug_acc = gather_test(student, test_loader, device)
    cls_a, dist_a, avg_a = eval_heads(student, test_loader, device)
    kd_aug_gap = sh["train_acc"][-1] - sh["val_acc"][-1]
    delta_kd = kd_aug_acc - vit_aug

    print(f"ViT+Aug+KD: test={kd_aug_acc:.4f} gap={kd_aug_gap:.4f} | heads CLS={cls_a:.4f} dist={dist_a:.4f} avg={avg_a:.4f}")
    print(f"Delta_KD|aug = {kd_aug_acc:.4f} - {vit_aug:.4f} = {delta_kd:+.4f}")

    # ---- Figures ----
    figure13a(vit_noaug, vit_kd_noaug, vit_aug, kd_aug_acc, cnn_aug_acc, R("fig13a_kd_aug.png"))
    plots.grouped_bar(
        ["CLS-head", "distill-head", "avg (infer)"],
        {"no-aug KD (§7.3)": list(heads_noaug), "aug KD (§7.4)": [cls_a, dist_a, avg_a]},
        R("fig13b_heads_aug.png"), "13b",
        "Per-head accuracy: did augmentation create dark knowledge?", "test accuracy")
    plots.confusion(lab, pred, R("fig13c_kd_aug_confusion.png"), "13c",
                    f"ViT+Aug+KD confusion matrix (test {kd_aug_acc:.3f})")

    save_results("distill_aug", {
        "cnn_aug_teacher": {"test_acc": cnn_aug_acc, "final_train_acc": cnn_aug_train},
        "vit_noaug": vit_noaug, "vit_kd_noaug": vit_kd_noaug, "vit_aug_noKD": vit_aug,
        "vit_aug_kd": {"test_acc": kd_aug_acc, "gap": kd_aug_gap,
                       "cls_head_acc": cls_a, "distill_head_acc": dist_a, "avg_acc": avg_a,
                       "train_time_sec": total_train_time(sh)},
        "delta_kd_given_aug": delta_kd,
    })
    print(f"DISTILL_AUG DONE | ViT+Aug {vit_aug:.4f} -> +KD {kd_aug_acc:.4f} (delta {delta_kd:+.4f}) "
          f"| teacher CNN+Aug {cnn_aug_acc:.4f} (train {cnn_aug_train:.4f})")


if __name__ == "__main__":
    main()
