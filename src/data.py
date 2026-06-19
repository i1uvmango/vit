"""CIFAR-10 loading, deterministic 45k/5k/10k split, and the two data figures.

Key design choices (documented in the report):
  * The 50k torchvision train set is split into 45k train / 5k val with a
    torch.Generator seeded at 42, so the split is identical across every run.
  * train / val / test use the SAME normalization. Augmentation is applied
    ONLY to the train transform and is OFF by default so that the baseline
    exposes its train-val gap (overfitting). Augmentation is reserved as a
    twist lever (STEP 5).
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T
from PIL import Image

from config import (
    DATA_DIR, CIFAR_MEAN, CIFAR_STD, CIFAR_CLASSES,
    N_TRAIN, N_VAL, BATCH_SIZE, NUM_WORKERS, SEED,
)


class CIFAR10Local(Dataset):
    """Drop-in CIFAR-10 dataset backed by the numpy arrays written by
    prepare_data.py (sourced from the official CIFAR-10, HF mirror). Mirrors the
    torchvision interface we rely on: exposes .data (N,32,32,3 uint8) and
    .targets, and __getitem__ returns (transformed PIL image, int label).
    """
    def __init__(self, root=DATA_DIR, train=True, transform=None):
        split = "train" if train else "test"
        self.data = np.load(os.path.join(root, f"{split}_data.npy"))
        self.targets = np.load(os.path.join(root, f"{split}_labels.npy")).astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.fromarray(self.data[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def _eval_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def _train_transform(augment: bool = False, strong: bool = False):
    """Train-time transform. augment=False -> normalize only (baseline)."""
    tfs = []
    if augment:
        tfs += [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
        if strong:
            # stronger augmentation lever for the optional twist
            tfs += [
                T.RandAugment(num_ops=2, magnitude=9),
                T.ColorJitter(0.2, 0.2, 0.2),
            ]
    tfs += [T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)]
    out = T.Compose(tfs)
    if augment and strong:
        # RandomErasing operates on tensors, so append after ToTensor
        out = T.Compose(tfs + [T.RandomErasing(p=0.25)])
    return out


def _split_indices():
    """Deterministic 45k/5k split of the 50k train set (seed 42)."""
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(N_TRAIN + N_VAL, generator=g).tolist()
    return perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_VAL]


def get_datasets(augment: bool = False, strong_aug: bool = False, download: bool = True):
    train_tf = _train_transform(augment=augment, strong=strong_aug)
    eval_tf = _eval_transform()
    # Two views of the same underlying train set: one augmented, one clean.
    full_aug = CIFAR10Local(DATA_DIR, train=True, transform=train_tf)
    full_eval = CIFAR10Local(DATA_DIR, train=True, transform=eval_tf)
    test = CIFAR10Local(DATA_DIR, train=False, transform=eval_tf)

    train_idx, val_idx = _split_indices()
    train_ds = Subset(full_aug, train_idx)
    val_ds = Subset(full_eval, val_idx)
    return train_ds, val_ds, test


def get_dataloaders(batch_size: int = BATCH_SIZE, augment: bool = False,
                    strong_aug: bool = False, download: bool = True):
    train_ds, val_ds, test_ds = get_datasets(augment, strong_aug, download)
    common = dict(num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def denormalize(img_tensor):
    """Undo normalization for visualization. img_tensor: (3,H,W)."""
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1)


# ---------------------------------------------------------------------------
# Figure 1 & 2  (imported by run scripts; kept here so the data module owns
# its own visualizations)
# ---------------------------------------------------------------------------
def figure_dataset_samples(save_path: str, n_per_class: int = 8):
    """Figure 1: a grid of CIFAR-10 samples, one row per class."""
    import matplotlib.pyplot as plt
    ds = CIFAR10Local(DATA_DIR, train=True)
    targets = np.array(ds.targets)
    fig, axes = plt.subplots(len(CIFAR_CLASSES), n_per_class,
                             figsize=(n_per_class * 1.1, len(CIFAR_CLASSES) * 1.1))
    rng = np.random.RandomState(SEED)
    for c, cname in enumerate(CIFAR_CLASSES):
        idxs = np.where(targets == c)[0]
        pick = rng.choice(idxs, n_per_class, replace=False)
        for j, k in enumerate(pick):
            ax = axes[c, j]
            ax.imshow(ds.data[k])
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(cname, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle("Figure 1. CIFAR-10 dataset samples (8 per class)", y=0.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_patch_split(save_path: str, patch_size: int = 4, img_index: int = 7):
    """Figure 2: how one image is divided into patch_size x patch_size patches."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ds = CIFAR10Local(DATA_DIR, train=True)
    img = ds.data[img_index]
    label = CIFAR_CLASSES[ds.targets[img_index]]
    grid = 32 // patch_size

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    # (a) original with grid overlay
    axes[0].imshow(img)
    for i in range(1, grid):
        axes[0].axhline(i * patch_size - 0.5, color="white", lw=0.8)
        axes[0].axvline(i * patch_size - 0.5, color="white", lw=0.8)
    axes[0].set_title(f"(a) original 32x32 ({label})")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # (b) one highlighted patch
    axes[1].imshow(img)
    axes[1].add_patch(Rectangle((-0.5, -0.5), patch_size, patch_size,
                                edgecolor="red", facecolor="none", lw=2))
    axes[1].set_title(f"(b) patch_size={patch_size} -> {grid}x{grid}={grid*grid} tokens")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    # (c) patches laid out with gaps
    axes[2].set_title("(c) flattened patch sequence")
    canvas = np.ones(((patch_size + 1) * grid, (patch_size + 1) * grid, 3), dtype=np.uint8) * 255
    for gy in range(grid):
        for gx in range(grid):
            patch = img[gy*patch_size:(gy+1)*patch_size, gx*patch_size:(gx+1)*patch_size]
            y0 = gy * (patch_size + 1); x0 = gx * (patch_size + 1)
            canvas[y0:y0+patch_size, x0:x0+patch_size] = patch
    axes[2].imshow(canvas)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    fig.suptitle("Figure 2. Patch splitting of one image", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
