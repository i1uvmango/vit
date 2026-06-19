"""Training / evaluation loop with per-epoch CSV logging and timing.

train_model returns a history dict and writes a CSV with one row per epoch:
    epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time_sec
Every experiment in the project trains through this single function so the
logged columns are identical across runs.
"""
import csv
import time
import math
import torch
import torch.nn as nn

from config import AMP_DTYPE


def _amp_dtype():
    return torch.bfloat16 if AMP_DTYPE == "bfloat16" else torch.float16


@torch.no_grad()
def evaluate(model, loader, device, return_preds=False):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    total, loss_sum, correct = 0, 0.0, 0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=_amp_dtype(), enabled=device.type == "cuda"):
            logits = model(x)
        loss_sum += crit(logits.float(), y).item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        if return_preds:
            all_preds.append(pred.cpu())
            all_labels.append(y.cpu())
    metrics = {"loss": loss_sum / total, "acc": correct / total}
    if return_preds:
        metrics["preds"] = torch.cat(all_preds).numpy()
        metrics["labels"] = torch.cat(all_labels).numpy()
    return metrics


def _cosine_warmup_lr(base_lr, epoch, total_epochs, warmup):
    if epoch < warmup:
        return base_lr * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total_epochs - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))


def train_model(model, train_loader, val_loader, device, *, epochs, lr,
                weight_decay, warmup_epochs, csv_path, name="model", verbose=True):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()
    amp = _amp_dtype()

    history = {k: [] for k in
               ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}

    for epoch in range(epochs):
        cur_lr = _cosine_warmup_lr(lr, epoch, epochs, warmup_epochs)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        model.train()
        t0 = time.time()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp, enabled=device.type == "cuda"):
                logits = model(x)
                loss = crit(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        epoch_time = time.time() - t0

        train_loss = run_loss / total
        train_acc = correct / total
        val = evaluate(model, val_loader, device)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["lr"].append(cur_lr)
        history["epoch_time"].append(epoch_time)

        if verbose:
            print(f"[{name}] epoch {epoch+1:02d}/{epochs} "
                  f"| train_loss {train_loss:.4f} acc {train_acc:.4f} "
                  f"| val_loss {val['loss']:.4f} acc {val['acc']:.4f} "
                  f"| lr {cur_lr:.2e} | {epoch_time:.1f}s", flush=True)

    _write_csv(csv_path, history)
    return history


def _write_csv(path, history):
    cols = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(history["epoch"])):
            w.writerow([history[c][i] for c in cols])


def total_train_time(history):
    return sum(history["epoch_time"])


def train_distill(student, teacher, train_loader, val_loader, device, *, epochs, lr,
                  weight_decay, warmup_epochs, csv_path, distill_alpha=0.5,
                  name="distill", verbose=True):
    """DeiT hard distillation.

    Teacher is FROZEN (eval mode, grads disabled) and only forwarded to produce
    hard pseudo-labels y_teacher = argmax(teacher(x)). The student has a CLS head
    and a distillation head:
        loss = alpha * CE(cls_logits, y_true) + (1-alpha) * CE(dist_logits, y_teacher)
    Validation uses the student's DeiT inference (average of the two heads), which
    is what evaluate() gets from student(x).
    """
    student.to(device); teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    amp = _amp_dtype()
    history = {k: [] for k in
               ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}

    for epoch in range(epochs):
        cur_lr = _cosine_warmup_lr(lr, epoch, epochs, warmup_epochs)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        student.train()
        t0 = time.time()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp, enabled=device.type == "cuda"):
                y_teacher = teacher(x).argmax(1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp, enabled=device.type == "cuda"):
                cls_logits, dist_logits = student(x, return_pair=True)
                loss = distill_alpha * ce(cls_logits, y) + (1 - distill_alpha) * ce(dist_logits, y_teacher)
            loss.backward()
            opt.step()
            run_loss += loss.item() * y.size(0)
            pred = (cls_logits.softmax(-1) + dist_logits.softmax(-1)).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        epoch_time = time.time() - t0

        train_loss = run_loss / total
        train_acc = correct / total
        val = evaluate(student, val_loader, device)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["lr"].append(cur_lr)
        history["epoch_time"].append(epoch_time)

        if verbose:
            print(f"[{name}] epoch {epoch+1:02d}/{epochs} "
                  f"| distill_loss {train_loss:.4f} train_acc {train_acc:.4f} "
                  f"| val_acc {val['acc']:.4f} | lr {cur_lr:.2e} | {epoch_time:.1f}s", flush=True)

    _write_csv(csv_path, history)
    return history
