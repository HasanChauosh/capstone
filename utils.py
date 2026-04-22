"""
utils.py
--------
Checkpointing, metrics, logging setup, and reproducibility helpers.
"""

import os
import json
import logging
import random
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import config


# ─────────────────────────────────────────────────────────────
# 1. LOGGING
# ─────────────────────────────────────────────────────────────

def setup_logging(log_dir: str = config.LOG_DIR):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "train.log"), encoding="utf-8"),
        ],
    )


# ─────────────────────────────────────────────────────────────
# 2. REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def ensure_numpy_compat():
    """Provide legacy NumPy module aliases needed to unpickle older artifacts."""
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


# ─────────────────────────────────────────────────────────────
# 3. DEVICE DETECTION  (auto single / multi GPU / CPU)
# ─────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        logging.getLogger(__name__).info(
            f"GPU(s) found: {n} — "
            + ", ".join(torch.cuda.get_device_name(i) for i in range(n))
        )
        return torch.device("cuda")
    logging.getLogger(__name__).warning("No GPU found — training on CPU (slow!)")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────
# 4. CHECKPOINTING
# ─────────────────────────────────────────────────────────────

def save_checkpoint(state: dict, path: str):
    """
    state dict should include:
        epoch, model_state_dict, optimizer_state_dict,
        scheduler_state_dict, best_val_loss, train_history,
        num_classes, label_classes
    """
    torch.save(state, path)
    logging.getLogger(__name__).info(f"Checkpoint saved -> {path}")


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, device=None):
    """
    Load a checkpoint. Returns the state dict so the caller can
    restore epoch, history, etc.
    """
    if device is None:
        device = get_device()
    ensure_numpy_compat()
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    if optimizer and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    logging.getLogger(__name__).info(
        f"Checkpoint loaded ← {path}  (epoch {state.get('epoch', '?')})"
    )
    return state


# ─────────────────────────────────────────────────────────────
# 5. ACCURACY HELPER
# ─────────────────────────────────────────────────────────────

def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


# ─────────────────────────────────────────────────────────────
# 6. HISTORY PLOTTING
# ─────────────────────────────────────────────────────────────

def plot_history(history: dict, save_dir: str = config.LOG_DIR):
    """Save loss & accuracy curves as PNG."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, key, title in zip(
        axes,
        ["total_loss", "recon_loss", "cls_loss"],
        ["Total Loss", "Reconstruction Loss", "Classification Loss"],
    ):
        if key in history["train"]:
            ax.plot(history["train"][key], label="Train")
        if key in history["val"]:
            ax.plot(history["val"][key],   label="Val")
        ax.set_title(title); ax.set_xlabel("Epoch")
        ax.legend(); ax.grid(True)

    plt.tight_layout()
    path = os.path.join(save_dir, "loss_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logging.getLogger(__name__).info(f"Loss curves saved -> {path}")

    # Accuracy plot
    if "accuracy" in history.get("val", {}):
        fig, ax = plt.subplots(figsize=(8, 5))
        if "accuracy" in history.get("train", {}):
            ax.plot(history["train"]["accuracy"], label="Train Acc")
        ax.plot(history["val"]["accuracy"], label="Val Acc")
        ax.set_title("Classification Accuracy")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
        ax.legend(); ax.grid(True)
        path = os.path.join(save_dir, "accuracy_curve.png")
        plt.savefig(path, dpi=150)
        plt.close()
        logging.getLogger(__name__).info(f"Accuracy curve saved -> {path}")


# ─────────────────────────────────────────────────────────────
# 7. EARLY STOPPING
# ─────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = config.EARLY_STOP_PATIENCE,
                 min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.stop      = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop
