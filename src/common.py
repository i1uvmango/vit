"""Shared helpers used by the run_* scripts: results JSON I/O and gathering
test-set tensors for the example / confusion / attention figures.
"""
import json
import os
import torch

from config import LOG_DIR
from engine import evaluate


def save_results(name: str, payload: dict):
    path = os.path.join(LOG_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_results(name: str) -> dict:
    with open(os.path.join(LOG_DIR, f"{name}.json")) as f:
        return json.load(f)


@torch.no_grad()
def gather_test(model, test_loader, device):
    """Run the test set once; return images, labels, preds and test accuracy.

    images are kept on CPU (normalized) so figures can denormalize them.
    """
    model.eval()
    imgs, labels, preds = [], [], []
    correct, total = 0, 0
    for x, y in test_loader:
        xb = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(xb)
        p = logits.argmax(1).cpu()
        imgs.append(x)            # normalized, CPU
        labels.append(y)
        preds.append(p)
        correct += (p == y).sum().item()
        total += y.size(0)
    images = torch.cat(imgs)
    labels = torch.cat(labels).numpy()
    preds = torch.cat(preds).numpy()
    return images, labels, preds, correct / total
