"""
dataset.py  (v2 — reads from preprocessed .npy keypoints)
----------------------------------------------------------
IMPORTANT: Run  python preprocess.py  BEFORE  python train.py.

Reads the metadata.csv produced by preprocess.py,
loads .npy keypoint files (shape: T x 17 x 3),
applies sliding windows, and returns PyTorch DataLoaders.
"""

import os
import csv
import pickle
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder

import config
from utils import ensure_numpy_compat

logger  = logging.getLogger(__name__)
META_CSV = Path("./data/metadata.csv")


# ─────────────────────────────────────────────────────────────
# 1. LOAD METADATA CSV
# ─────────────────────────────────────────────────────────────

def load_metadata() -> list:
    if not META_CSV.exists():
        raise FileNotFoundError(
            f"{META_CSV} not found.\n"
            "Run:  python preprocess.py   first!"
        )
    rows = []
    with open(META_CSV, "r") as f:
        for row in csv.DictReader(f):
            if Path(row["npy_path"]).exists():
                rows.append(row)
    logger.info(f"Loaded {len(rows)} valid samples from metadata")
    return rows


# ─────────────────────────────────────────────────────────────
# 2. BUILD SLIDING WINDOWS
# ─────────────────────────────────────────────────────────────

def build_windows(metadata: list, seq_len: int, step: int):
    """
    Load each .npy (T, 17, 3), flatten to (T, 51),
    then slice into overlapping windows of length seq_len.
    """
    windows, labels = [], []
    skipped = 0

    for row in metadata:
        try:
            kp = np.load(row["npy_path"])           # (T, 17, 3)
        except Exception as e:
            logger.warning(f"Cannot load {row['npy_path']}: {e}")
            skipped += 1
            continue

        T = kp.shape[0]
        if T < seq_len:
            skipped += 1
            continue

        kp_flat = kp.reshape(T, -1).astype(np.float32)  # (T, 51)
        label   = row["label"]

        for start in range(0, T - seq_len + 1, step):
            windows.append(kp_flat[start : start + seq_len])
            labels.append(label)

    logger.info(
        f"Built {len(windows)} windows "
        f"({len(metadata)-skipped} samples used, {skipped} skipped)"
    )
    return windows, labels


# ─────────────────────────────────────────────────────────────
# 3. NORMALIZER
# ─────────────────────────────────────────────────────────────

class PoseNormalizer:
    def __init__(self):
        self.mean = None
        self.std  = None

    def fit(self, windows):
        data      = np.concatenate(windows, axis=0)
        self.mean = data.mean(axis=0)
        self.std  = data.std(axis=0) + 1e-8
        logger.info(f"Normalizer fit on {len(windows)} windows")

    def transform(self, windows):
        return [(w - self.mean) / self.std for w in windows]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"mean": self.mean, "std": self.std}, f)
        logger.info(f"Normalizer saved -> {path}")

    def load(self, path):
        ensure_numpy_compat()
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.mean, self.std = d["mean"], d["std"]


# ─────────────────────────────────────────────────────────────
# 4. PYTORCH DATASET
# ─────────────────────────────────────────────────────────────

class PoseWindowDataset(Dataset):
    def __init__(self, windows, labels, label_encoder):
        self.windows       = windows
        self.label_indices = label_encoder.transform(labels)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        seq   = torch.tensor(self.windows[idx], dtype=torch.float32)
        label = torch.tensor(int(self.label_indices[idx]), dtype=torch.long)
        return seq, label


# ─────────────────────────────────────────────────────────────
# 5. MAIN: get_dataloaders()
# ─────────────────────────────────────────────────────────────

def get_dataloaders(seed: int = config.SEED):
    metadata = load_metadata()

    if config.EXERCISES is not None:
        metadata = [r for r in metadata if r["label"] in config.EXERCISES]
        logger.info(f"After filter: {len(metadata)} samples")

    all_windows, all_labels = build_windows(
        metadata, config.SEQ_LEN, config.STEP_SIZE
    )

    if not all_windows:
        raise RuntimeError(
            "No windows built — run python preprocess.py first "
            "and check data/keypoints/ for .npy files."
        )

    # Label encode
    le = LabelEncoder()
    le.fit(all_labels)
    num_classes = len(le.classes_)
    logger.info(f"Classes ({num_classes}): {list(le.classes_)}")

    # Split
    n    = len(all_windows)
    rng  = np.random.default_rng(seed)
    idxs = rng.permutation(n)
    n_tr  = int(n * config.TRAIN_RATIO)
    n_val = int(n * config.VAL_RATIO)
    tr_i, val_i, te_i = (idxs[:n_tr],
                          idxs[n_tr:n_tr+n_val],
                          idxs[n_tr+n_val:])

    def sub(idx):
        return ([all_windows[i] for i in idx],
                [all_labels[i]  for i in idx])

    tr_w, tr_l   = sub(tr_i)
    val_w, val_l = sub(val_i)
    te_w, te_l   = sub(te_i)
    logger.info(f"Split -> train={len(tr_w)} val={len(val_w)} test={len(te_w)}")

    # Normalize (fit on train only)
    normalizer = PoseNormalizer()
    normalizer.fit(tr_w)
    normalizer.save(os.path.join(config.CHECKPOINT_DIR, "normalizer.pkl"))
    tr_w  = normalizer.transform(tr_w)
    val_w = normalizer.transform(val_w)
    te_w  = normalizer.transform(te_w)

    # Save label encoder
    le_path = os.path.join(config.CHECKPOINT_DIR, "label_encoder.pkl")
    with open(le_path, "wb") as f:
        pickle.dump(le, f)
    logger.info(f"Label encoder saved -> {le_path}")

    # DataLoaders
    kw = dict(batch_size=config.BATCH_SIZE,
              num_workers=min(4, os.cpu_count() or 1),
              pin_memory=True)
    return (
        DataLoader(PoseWindowDataset(tr_w,  tr_l,  le), shuffle=True,  **kw),
        DataLoader(PoseWindowDataset(val_w, val_l, le), shuffle=False, **kw),
        DataLoader(PoseWindowDataset(te_w,  te_l,  le), shuffle=False, **kw),
        num_classes, normalizer, le,
    )
