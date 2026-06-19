"""Convert the Hugging Face CIFAR-10 parquets (downloaded into data/) into the
numpy arrays consumed by data.CIFAR10Local.

We sidestep torchvision.datasets.CIFAR10 because it md5-verifies the official
tar; a hand-built copy would be rejected. The HF parquet (uoft-cs/cifar10) is
byte-identical CIFAR-10 served from a fast CDN.

Output (in data/):
  train_data.npy  (50000, 32, 32, 3) uint8     train_labels.npy (50000,) int64
  test_data.npy   (10000, 32, 32, 3) uint8     test_labels.npy  (10000,) int64
"""
import io
import os
import sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def convert(parquet_path):
    table = pq.read_table(parquet_path)
    imgs = table.column("img").to_pylist()
    labels = np.array(table.column("label").to_pylist(), dtype=np.int64)
    arr = np.zeros((len(imgs), 32, 32, 3), dtype=np.uint8)
    for i, rec in enumerate(imgs):
        img = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
        arr[i] = np.asarray(img, dtype=np.uint8)
    return arr, labels


def main():
    train_pq = os.path.join(DATA_DIR, "train.parquet")
    test_pq = os.path.join(DATA_DIR, "test.parquet")
    for p in (train_pq, test_pq):
        if not os.path.exists(p):
            sys.exit(f"missing {p} -- download the HF parquets first")

    print("converting train.parquet ...")
    tr_x, tr_y = convert(train_pq)
    print("converting test.parquet ...")
    te_x, te_y = convert(test_pq)

    np.save(os.path.join(DATA_DIR, "train_data.npy"), tr_x)
    np.save(os.path.join(DATA_DIR, "train_labels.npy"), tr_y)
    np.save(os.path.join(DATA_DIR, "test_data.npy"), te_x)
    np.save(os.path.join(DATA_DIR, "test_labels.npy"), te_y)

    print(f"train: {tr_x.shape} {tr_x.dtype} labels {tr_y.shape} range[{tr_y.min()},{tr_y.max()}]")
    print(f"test : {te_x.shape} {te_x.dtype} labels {te_y.shape} range[{te_y.min()},{te_y.max()}]")
    # sanity: class balance
    print("train class counts:", np.bincount(tr_y).tolist())
    print("test  class counts:", np.bincount(te_y).tolist())
    print("PREPARE DONE")


if __name__ == "__main__":
    main()
