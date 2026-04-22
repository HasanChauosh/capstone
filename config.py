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
DATASET_DIR  = "./Bicep Curl/g1/fit3d"   # Local directory path
EXERCISES    = None                       # None = all; or list e.g. ["bicep_curl"]

# ─────────────────────────────────────────────
# SEQUENCE (sliding window)
# ─────────────────────────────────────────────
SEQ_LEN   = 60    # frames per window (≈2 sec at 30fps)
STEP_SIZE = 30    # stride (50% overlap)

# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────
# FIT3D uses 17 H36M joints × 3 coords = 51 features per frame
NUM_JOINTS  = 17
COORDS      = 3
INPUT_SIZE  = NUM_JOINTS * COORDS   # 51

HIDDEN_SIZE = 256    # LSTM hidden units
NUM_LAYERS  = 2      # stacked LSTM layers
LATENT_DIM  = 128    # bottleneck dimension
DROPOUT     = 0.3

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
BATCH_SIZE    = 64
EPOCHS        = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
GRAD_CLIP     = 1.0     # gradient clipping max norm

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
LR_PATIENCE = 10    # epochs to wait before reducing LR
LR_FACTOR   = 0.5   # multiply LR by this on plateau
LR_MIN      = 1e-6  # minimum LR

# ─────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────
EARLY_STOP_PATIENCE = 20   # epochs without improvement → stop

# ─────────────────────────────────────────────
# MIXED PRECISION
# ─────────────────────────────────────────────
USE_AMP = True

# ─────────────────────────────────────────────
# CHECKPOINTING & LOGGING
# ─────────────────────────────────────────────
CHECKPOINT_DIR = "./checkpoints"
LOG_DIR        = "./logs"
SAVE_EVERY     = 5     # save checkpoint every N epochs
LOG_INTERVAL   = 10    # log training loss every N batches

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42

# ─────────────────────────────────────────────────────────────────────────────
# FORM DETECTION THRESHOLDS  (used in stream_bicep.py)
# ─────────────────────────────────────────────────────────────────────────────
#
# FORM_THRESHOLD — legacy single-threshold fallback
FORM_THRESHOLD = 0.65

# Phase-specific thresholds for bicep stream
#   Up phase   (Start/Mid/Peak Lift): stricter
#   Down phase (Start/Mid Drop, Full Extension): more tolerant
UP_FORM_THRESHOLD = 1.25
DOWN_FORM_THRESHOLD = 3.00

# ELBOW_FLARE_THRESHOLD — max allowed horizontal elbow-to-hip distance (metres)
#   In H36M world space. A properly tucked curl keeps elbows ~0.10–0.15 m
#   from hips. Flaring curls push elbows out to 0.20–0.35 m.
#   → Default 0.18 m catches obvious flare without false-flagging wide grips.
ELBOW_FLARE_THRESHOLD = 0.24

# ─────────────────────────────────────────────
# AUTO-DERIVED (do not edit)
# ─────────────────────────────────────────────
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,        exist_ok=True)