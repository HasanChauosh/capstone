"""
config.py
---------
All hyperparameters and paths in one place.
Edit this file before training — nothing else needs to change.
"""

import os

# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
DATASET_DIR       = "./Bicep Curl/g1/fit3d"    # Local directory path
EXERCISES         = None                      # None = all exercises; or list e.g. ["squat"]

# ─────────────────────────────────────────────
# SEQUENCE (sliding window)
# ─────────────────────────────────────────────
SEQ_LEN   = 60      # frames per window  (≈2 sec at 30fps)
STEP_SIZE = 30      # stride of sliding window (50% overlap)

# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────
# FIT3D uses 17 H36M joints × 3 coords = 51 features per frame
NUM_JOINTS   = 17
COORDS       = 3
INPUT_SIZE   = NUM_JOINTS * COORDS   # 51

HIDDEN_SIZE  = 256    # LSTM hidden units
NUM_LAYERS   = 2      # stacked LSTM layers
LATENT_DIM   = 128    # bottleneck dimension
DROPOUT      = 0.3

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
BATCH_SIZE       = 64
EPOCHS           = 100
LEARNING_RATE    = 1e-3
WEIGHT_DECAY     = 1e-4
GRAD_CLIP        = 1.0           # gradient clipping max norm

# Loss weights (total = α·recon + β·class)
ALPHA = 0.7   # reconstruction weight
BETA  = 0.3   # classification weight

# Train / Val / Test split
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO = 1 - TRAIN_RATIO - VAL_RATIO = 0.15

# ─────────────────────────────────────────────
# LEARNING RATE SCHEDULER
# ─────────────────────────────────────────────
LR_PATIENCE  = 10     # epochs to wait before reducing LR
LR_FACTOR    = 0.5    # multiply LR by this on plateau
LR_MIN       = 1e-6   # minimum LR

# ─────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────
EARLY_STOP_PATIENCE = 20   # epochs without improvement → stop

# ─────────────────────────────────────────────
# MIXED PRECISION  (set False if GPU is old / not Ampere)
# ─────────────────────────────────────────────
USE_AMP = True

# ─────────────────────────────────────────────
# CHECKPOINTING & LOGGING
# ─────────────────────────────────────────────
CHECKPOINT_DIR  = "./checkpoints"
LOG_DIR         = "./logs"
SAVE_EVERY      = 5          # save checkpoint every N epochs (in addition to best)
LOG_INTERVAL    = 10         # log training loss every N batches

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────
# AUTO-DERIVED (do not edit)
# ─────────────────────────────────────────────
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,        exist_ok=True)
