"""Global configuration for the CIFAR-10 ViT experiment pipeline.

All experiments import constants from here so that the environment table in the
report and the actual runs never drift apart. Seed is fixed to 42 everywhere.
"""
import os

# ----------------------------------------------------------------------------
# Paths (everything is anchored to the project root = parent of src/)
# ----------------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
RES_DIR = os.path.join(ROOT_DIR, "res")
LOG_DIR = os.path.join(RES_DIR, "logs")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")

for _d in (DATA_DIR, RES_DIR, LOG_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Data: CIFAR-10
# ----------------------------------------------------------------------------
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CIFAR_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
N_TRAIN = 45_000
N_VAL = 5_000
N_TEST = 10_000

# ----------------------------------------------------------------------------
# Common training hyper-parameters (shared across every experiment)
# ----------------------------------------------------------------------------
BATCH_SIZE = 256
EPOCHS = 30
LR = 3e-4                 # AdamW base LR (cosine-annealed to 0)
WEIGHT_DECAY_VIT = 0.05   # ViT likes strong weight decay
WEIGHT_DECAY_CNN = 5e-4   # CNN uses lighter regularization
OPTIMIZER = "AdamW"
WARMUP_EPOCHS = 3
NUM_WORKERS = 8
AMP_DTYPE = "bfloat16"    # RTX 4090 supports bf16 autocast

# ----------------------------------------------------------------------------
# ViT baseline architecture (the reference configuration for STEP 1)
# ----------------------------------------------------------------------------
VIT_BASELINE = dict(
    img_size=32,
    patch_size=4,
    in_chans=3,
    num_classes=10,
    embed_dim=256,
    depth=6,
    num_heads=8,
    mlp_ratio=2.0,   # MLP hidden = embed_dim * 2 = 512
    dropout=0.0,
    pool="cls",
    use_pe=True,
)

# ----------------------------------------------------------------------------
# Augmentation toggle (used by the 2x2 ablation, run_ablation.py).
# Applied to the TRAIN transform ONLY (prepended before ToTensor/Normalize);
# val/test always stay normalize-only. Enabled via get_dataloaders(augment=True).
# ----------------------------------------------------------------------------
AUGMENT = False  # default baseline = no augmentation
AUGMENT_OPS = "RandomCrop(32, padding=4) + RandomHorizontalFlip()"

# ----------------------------------------------------------------------------
# Knowledge Distillation (DeiT hard distillation, run_distill.py / §7.3).
# Student = baseline ViT + distillation token (+~3K params). Teacher = the
# trained CNN baseline (frozen, eval). Loss = alpha*CE(cls, y_true) +
# (1-alpha)*CE(distill, argmax teacher). Trained no-aug for apples-to-apples
# comparison with the ViT baseline (0.695) and the Hybrid twist (0.671).
# ----------------------------------------------------------------------------
KD = dict(
    teacher_ckpt="cnn_baseline.pt",
    distill_token=True,
    distill_alpha=0.5,   # weight on CE(cls, y_true); (1-alpha) on CE(distill, y_teacher)
)
