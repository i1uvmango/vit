"""STEP 7 -- Knowledge Distillation (DeiT hard distillation).

Counterpart to §7.1: instead of transplanting the CNN's *structure* (Hybrid,
which failed: 0.671 < 0.695), transfer the CNN's *learned decision function* to
a ViT via a DeiT distillation token. Trained NO-AUG so it is apples-to-apples
with the ViT baseline (0.695) and the Hybrid twist (0.671).

  teacher  = frozen CNN baseline (0.837), eval, forward-only
  student  = baseline ViT + distillation token (+~3K params, encoder identical)
  loss     = 0.5*CE(cls, y_true) + 0.5*CE(distill, argmax teacher)
  inference= argmax( softmax(cls) + softmax(distill) )

Emits Figure 12a..e. Reuses ViT no-KD / CNN teacher / Hybrid numbers from JSON.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from config import (VIT_BASELINE, KD, RES_DIR, LOG_DIR, CKPT_DIR, EPOCHS, LR,
                    WEIGHT_DECAY_VIT, WARMUP_EPOCHS)
from utils import set_seed, get_device, count_params
from data import get_dataloaders
from models import build_vit, build_cnn
from engine import train_distill, total_train_time
from common import gather_test, save_results, load_results
import plots

R = lambda f: os.path.join(RES_DIR, f)


@torch.no_grad()
def eval_heads(model, loader, device):
    """Separate test accuracy of CLS head, distill head, and their average."""
    model.eval()
    cls_c = dist_c = avg_c = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cls_logits, dist_logits = model(x, return_pair=True)
        yc = cls_logits.argmax(1).cpu()
        yd = dist_logits.argmax(1).cpu()
        ya = (cls_logits.softmax(-1) + dist_logits.softmax(-1)).argmax(1).cpu()
        cls_c += (yc == y).sum().item()
        dist_c += (yd == y).sum().item()
        avg_c += (ya == y).sum().item()
        total += y.size(0)
    return cls_c / total, dist_c / total, avg_c / total


def main():
    device = get_device()
    train_loader, val_loader, test_loader = get_dataloaders(augment=False)

    base = load_results("baselines")
    tw = load_results("twist")
    vit_nokd = base["vit"]      # 0.695 (no-KD reference, reused)
    cnn_ref = base["cnn"]       # 0.837 teacher
    hybrid = tw["hybrid"]       # 0.671 (structure-transfer, reused)
    vit_gap = vit_nokd["final_train_acc"] - vit_nokd["final_val_acc"]

    # ---- teacher: frozen CNN ----
    teacher = build_cnn()
    teacher.load_state_dict(torch.load(os.path.join(CKPT_DIR, KD["teacher_ckpt"]), map_location=device))
    teacher.to(device).eval()
    print(f"[teacher] CNN (frozen) test={cnn_ref['test_acc']:.4f}")

    # ---- student: ViT + distillation token ----
    set_seed()
    cfg = dict(VIT_BASELINE); cfg["distill_token"] = True
    student = build_vit(cfg)
    sp = count_params(student)
    print(f"[student] ViT+distill params={sp:,} (baseline {vit_nokd['params']:,}, +{sp-vit_nokd['params']})")

    h = train_distill(student, teacher, train_loader, val_loader, device, epochs=EPOCHS, lr=LR,
                      weight_decay=WEIGHT_DECAY_VIT, warmup_epochs=WARMUP_EPOCHS,
                      csv_path=os.path.join(LOG_DIR, "distill.csv"),
                      distill_alpha=KD["distill_alpha"], name="DeiT-KD")
    torch.save(student.state_dict(), os.path.join(CKPT_DIR, "distill_vit.pt"))

    img, lab, pred, kd_acc = gather_test(student, test_loader, device)
    cls_acc, dist_acc, avg_acc = eval_heads(student, test_loader, device)
    kd_gap = h["train_acc"][-1] - h["val_acc"][-1]
    print(f"ViT+DeiT-KD test={kd_acc:.4f} (no-KD {vit_nokd['test_acc']:.4f}) gap={kd_gap:.4f}")
    print(f"heads: CLS={cls_acc:.4f} distill={dist_acc:.4f} avg={avg_acc:.4f}")

    # ---------------- Figures 12a..e ----------------
    plots.distill_acc_bar(vit_nokd["test_acc"], kd_acc, cnn_ref["test_acc"], hybrid["test_acc"],
                          R("fig12a_distill_acc.png"), 12,
                          "DeiT KD -- test accuracy (structure §7.1 vs knowledge transfer)")
    plots.ablation_curves(
        {"ViT no-KD": vit_nokd["history"], "ViT+DeiT-KD": h},
        {"ViT no-KD": dict(color="tab:blue", lw=1.3, ls="--", alpha=0.5),
         "ViT+DeiT-KD": dict(color="tab:green", lw=2)},
        R("fig12b_distill_curves.png"), 12,
        "DeiT KD -- learning curves (no-KD dashed vs KD solid)")
    plots.bar(["ViT no-KD", "ViT+DeiT-KD"], [vit_gap, kd_gap], R("fig12c_distill_gap.png"),
              12, "DeiT KD -- train-val gap", "train_acc - val_acc",
              color=["tab:blue", "tab:green"])
    plots.confusion(lab, pred, R("fig12d_distill_confusion.png"), 12,
                    f"ViT+DeiT-KD confusion matrix (test {kd_acc:.3f})")
    plots.bar(["CLS-head", "distill-head", "avg (infer)"], [cls_acc, dist_acc, avg_acc],
              R("fig12e_head_acc.png"), 12, "DeiT KD -- per-head test accuracy",
              "test accuracy", color=["tab:blue", "tab:red", "tab:green"])

    save_results("distill", {
        "vit_nokd": {"test_acc": vit_nokd["test_acc"], "gap": vit_gap, "params": vit_nokd["params"]},
        "cnn_teacher": {"test_acc": cnn_ref["test_acc"], "params": cnn_ref["params"]},
        "hybrid_ref": {"test_acc": hybrid["test_acc"]},
        "vit_kd": {"test_acc": kd_acc, "gap": kd_gap, "params": sp,
                   "cls_head_acc": cls_acc, "distill_head_acc": dist_acc, "avg_acc": avg_acc,
                   "train_time_sec": total_train_time(h)},
        "delta_kd": kd_acc - vit_nokd["test_acc"],
        "config": {"distill_alpha": KD["distill_alpha"], "teacher": KD["teacher_ckpt"], "aug": False},
    })
    print(f"DISTILL DONE | ViT {vit_nokd['test_acc']:.4f} -> KD {kd_acc:.4f} "
          f"(delta {kd_acc-vit_nokd['test_acc']:+.4f}) | teacher CNN {cnn_ref['test_acc']:.4f} "
          f"| Hybrid {hybrid['test_acc']:.4f}")


if __name__ == "__main__":
    main()
