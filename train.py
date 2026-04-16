"""
train.py
--------
Main training script for the LSTM Autoencoder + Classifier.

Run:
    python train.py                   # fresh training
    python train.py --resume          # resume from latest checkpoint
    python train.py --resume --ckpt checkpoints/best_model.pt

GPU auto-detected. Multi-GPU uses DataParallel automatically.
"""

import os
import json
import argparse
import logging
import time

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model   import build_model, CombinedLoss
from utils   import (
    setup_logging, set_seed, get_device,
    save_checkpoint, load_checkpoint,
    compute_accuracy, plot_history, EarlyStopping,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  ONE EPOCH — TRAIN
# ═══════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, criterion,
                    scaler, device, epoch, writer):
    model.train()
    total_loss = recon_loss_sum = cls_loss_sum = acc_sum = 0.0
    n_batches  = len(loader)

    loader_pbar = tqdm(loader, desc=f"Epoch {epoch+1} Batches", leave=False)
    for batch_idx, (seqs, labels) in enumerate(loader_pbar):
        seqs   = seqs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=config.USE_AMP):
            outputs = model(seqs)
            loss, rl, cl = criterion(outputs, seqs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        acc = compute_accuracy(outputs["logits"], labels)

        total_loss    += loss.item()
        recon_loss_sum += rl
        cls_loss_sum  += cl
        acc_sum       += acc

        # ── batch-level logging ────────────────────────────────
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            global_step = epoch * n_batches + batch_idx
            loader_pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.3f}")
            if writer:
                writer.add_scalar("Batch/TrainLoss", loss.item(), global_step)

    n = n_batches
    return {
        "total_loss": total_loss / n,
        "recon_loss": recon_loss_sum / n,
        "cls_loss"  : cls_loss_sum / n,
        "accuracy"  : acc_sum / n,
    }


# ═══════════════════════════════════════════════════════════════
#  ONE EPOCH — VALIDATE
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = recon_loss_sum = cls_loss_sum = acc_sum = 0.0
    n_batches  = len(loader)

    for seqs, labels in loader:
        seqs   = seqs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=config.USE_AMP):
            outputs = model(seqs)
            loss, rl, cl = criterion(outputs, seqs, labels)

        acc = compute_accuracy(outputs["logits"], labels)
        total_loss    += loss.item()
        recon_loss_sum += rl
        cls_loss_sum  += cl
        acc_sum       += acc

    n = n_batches
    return {
        "total_loss": total_loss / n,
        "recon_loss": recon_loss_sum / n,
        "cls_loss"  : cls_loss_sum / n,
        "accuracy"  : acc_sum / n,
    }


# ═══════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════

def train(resume: bool = False, ckpt_path: str = None):
    setup_logging()
    set_seed(config.SEED)
    device = get_device()

    # ── TensorBoard writer ───────────────────────────────────────
    writer = SummaryWriter(log_dir=config.LOG_DIR)

    # ── data ─────────────────────────────────────────────────────
    logger.info("Preparing data loaders ...")
    (train_loader, val_loader, test_loader,
     num_classes, normalizer, le) = get_dataloaders(seed=config.SEED)
    logger.info(f"num_classes = {num_classes}")

    # ── model ────────────────────────────────────────────────────
    model = build_model(num_classes)

    # Multi-GPU: wrap in DataParallel if >1 GPU available
    if torch.cuda.device_count() > 1:
        logger.info(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    model = model.to(device)

    # ── optimizer & scheduler ────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = config.LEARNING_RATE,
        weight_decay = config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=config.LR_PATIENCE,
        factor=config.LR_FACTOR, min_lr=config.LR_MIN
    )
    criterion = CombinedLoss(alpha=config.ALPHA, beta=config.BETA)
    scaler    = GradScaler(enabled=config.USE_AMP)
    early_stopper = EarlyStopping(patience=config.EARLY_STOP_PATIENCE)

    # ── history dict ─────────────────────────────────────────────
    history = {
        "train": {"total_loss":[], "recon_loss":[], "cls_loss":[], "accuracy":[]},
        "val"  : {"total_loss":[], "recon_loss":[], "cls_loss":[], "accuracy":[]},
    }
    best_val_loss = float("inf")
    start_epoch   = 0

    # ── resume from checkpoint ───────────────────────────────────
    if resume:
        if ckpt_path is None:
            # auto-find latest checkpoint
            ckpts = [f for f in os.listdir(config.CHECKPOINT_DIR)
                     if f.endswith(".pt") and "latest" in f]
            if ckpts:
                ckpt_path = os.path.join(config.CHECKPOINT_DIR, sorted(ckpts)[-1])
        if ckpt_path and os.path.exists(ckpt_path):
            raw_model = model.module if hasattr(model, "module") else model
            state = load_checkpoint(ckpt_path, raw_model,
                                    optimizer, scheduler, device)
            start_epoch   = state.get("epoch", 0) + 1
            best_val_loss = state.get("best_val_loss", float("inf"))
            if "history" in state:
                history = state["history"]
            logger.info(f"Resuming from epoch {start_epoch}")
        else:
            logger.warning("No checkpoint found — starting fresh.")

    # ════════════════════════════════════════════════════════════
    #  TRAINING LOOP
    # ════════════════════════════════════════════════════════════
    logger.info(f"Starting training for {config.EPOCHS} epochs ...")

    epoch_pbar = tqdm(total=config.EPOCHS, initial=start_epoch, desc="Epochs (out of 100)")
    for epoch in range(start_epoch, config.EPOCHS):
        t0 = time.time()

        # ── train ──────────────────────────────────────────────
        tr_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            scaler, device, epoch, writer,
        )
        # ── validate ───────────────────────────────────────────
        val_metrics = validate(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        # ── log epoch summary ──────────────────────────────────
        logger.info(
            f"Epoch [{epoch+1:3d}/{config.EPOCHS}] "
            f"| lr={current_lr:.2e} "
            f"| train_loss={tr_metrics['total_loss']:.4f} "
            f"  recon={tr_metrics['recon_loss']:.4f} "
            f"  cls={tr_metrics['cls_loss']:.4f} "
            f"  acc={tr_metrics['accuracy']:.3f} "
            f"| val_loss={val_metrics['total_loss']:.4f} "
            f"  val_acc={val_metrics['accuracy']:.3f} "
            f"| {elapsed:.1f}s"
        )

        # TensorBoard
        for prefix, mets in [("Train", tr_metrics), ("Val", val_metrics)]:
            for k, v in mets.items():
                writer.add_scalar(f"{prefix}/{k}", v, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        # ── update history ─────────────────────────────────────
        for k in tr_metrics:
            history["train"][k].append(tr_metrics[k])
            history["val"][k].append(val_metrics[k])

        # ── LR scheduler ───────────────────────────────────────
        scheduler.step(val_metrics["total_loss"])

        # ── checkpoint: best model ─────────────────────────────
        raw_model = model.module if hasattr(model, "module") else model
        label_classes = le.classes_.tolist()

        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            save_checkpoint(
                {
                    "epoch"              : epoch,
                    "model_state_dict"   : raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss"      : best_val_loss,
                    "val_metrics"        : val_metrics,
                    "history"            : history,
                    "num_classes"        : num_classes,
                    "label_classes"      : label_classes,
                    "config"             : {
                        k: getattr(config, k)
                        for k in ["INPUT_SIZE","HIDDEN_SIZE","NUM_LAYERS",
                                  "LATENT_DIM","SEQ_LEN","DROPOUT",
                                  "ALPHA","BETA"]
                    },
                },
                os.path.join(config.CHECKPOINT_DIR, "best_model.pt"),
            )

        # ── checkpoint: latest (overwrite each epoch) ──────────
        save_checkpoint(
            {
                "epoch"              : epoch,
                "model_state_dict"   : raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss"      : best_val_loss,
                "history"            : history,
                "num_classes"        : num_classes,
                "label_classes"      : label_classes,
            },
            os.path.join(config.CHECKPOINT_DIR, "latest_model.pt"),
        )

        # ── checkpoint: every N epochs (permanent snapshot) ────
        if (epoch + 1) % config.SAVE_EVERY == 0:
            save_checkpoint(
                {
                    "epoch"             : epoch,
                    "model_state_dict"  : raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss"     : best_val_loss,
                    "history"           : history,
                    "num_classes"       : num_classes,
                    "label_classes"     : label_classes,
                },
                os.path.join(config.CHECKPOINT_DIR,
                             f"epoch_{epoch+1:04d}.pt"),
            )

        # ── early stopping ─────────────────────────────────────
        if early_stopper.step(val_metrics["total_loss"]):
            logger.info(
                f"Early stopping triggered at epoch {epoch+1} "
                f"(no improvement for {config.EARLY_STOP_PATIENCE} epochs)"
            )
            break
            
        epoch_pbar.update(1)
        epoch_pbar.set_postfix(val_loss=f"{val_metrics['total_loss']:.4f}", val_acc=f"{val_metrics['accuracy']:.3f}")
        
    epoch_pbar.close()

    # ════════════════════════════════════════════════════════════
    #  POST-TRAINING
    # ════════════════════════════════════════════════════════════
    writer.close()
    plot_history(history)

    # ── save history as JSON ───────────────────────────────────
    hist_path = os.path.join(config.LOG_DIR, "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved -> {hist_path}")

    # ── final test evaluation ──────────────────────────────────
    logger.info("Loading best model for test evaluation ...")
    best_ckpt_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    raw_model = model.module if hasattr(model, "module") else model
    load_checkpoint(best_ckpt_path, raw_model, device=device)

    test_metrics = validate(raw_model.to(device), test_loader, criterion, device)
    logger.info(
        f"TEST RESULTS -> "
        f"loss={test_metrics['total_loss']:.4f}  "
        f"recon={test_metrics['recon_loss']:.4f}  "
        f"cls={test_metrics['cls_loss']:.4f}  "
        f"acc={test_metrics['accuracy']:.4f}"
    )

    result_path = os.path.join(config.LOG_DIR, "test_results.json")
    with open(result_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    logger.info(f"Test results saved -> {result_path}")
    logger.info("Training complete [OK]")


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train LSTM Autoencoder + Classifier on FIT3D"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from latest checkpoint",
    )
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Path to a specific checkpoint to resume from",
    )
    args = parser.parse_args()
    train(resume=args.resume, ckpt_path=args.ckpt)
