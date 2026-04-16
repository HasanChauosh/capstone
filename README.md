# FIT3D LSTM Autoencoder + Classifier
### Capstone: Multimodal Personalized Fitness Trainer
**PES University | PW26_GT_05 | Guide: Dr. Gayathri T.**

---

## Project Structure

```
fit3d_lstm/
├── config.py       ← ALL hyperparameters (edit this first)
├── dataset.py      ← FIT3D loading, windowing, normalization
├── model.py        ← LSTM Encoder + Decoder + Classifier
├── train.py        ← Main training loop
├── inference.py    ← Run predictions on new video / .npy
├── utils.py        ← Checkpointing, logging, early stopping
├── requirements.txt
├── checkpoints/    ← Saved model weights (auto-created)
└── logs/           ← TensorBoard logs + curves (auto-created)
```

---

## Step 1 — Setup Environment on College GPU Machine

```bash
# Create a virtual environment (works with both conda and pip)
python -m venv fit3d_env
source fit3d_env/bin/activate          # Linux / Mac
# OR on Windows: fit3d_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify GPU is visible
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

**If using Conda instead:**
```bash
conda create -n fit3d python=3.10
conda activate fit3d
pip install -r requirements.txt
```

---

## Step 2 — HuggingFace Login (needed for FIT3D)

```bash
pip install huggingface_hub
huggingface-cli login
# Paste your HuggingFace token (get it from huggingface.co/settings/tokens)
```

---

## Step 3 — Edit Config (IMPORTANT — do this before training)

Open `config.py` and check:

| Parameter     | Default | What to change                          |
|---------------|---------|-----------------------------------------|
| `SEQ_LEN`     | 60      | Frames per window (60 = 2s at 30fps)   |
| `BATCH_SIZE`  | 64      | Reduce to 32 if GPU runs out of memory  |
| `EPOCHS`      | 100     | Increase for better results             |
| `USE_AMP`     | True    | Set False if GPU is older than RTX 20xx |
| `HIDDEN_SIZE` | 256     | Increase to 512 for larger GPU          |

---

## Step 4 — Run Training

```bash
# Fresh training
python train.py

# Resume from where you left off
python train.py --resume

# Resume from a specific checkpoint
python train.py --resume --ckpt checkpoints/epoch_0050.pt
```

---

## Step 5 — Monitor Training (TensorBoard)

```bash
tensorboard --logdir=logs
# Open browser → http://localhost:6006
```

---

## Step 6 — Inference on New Data

```bash
# From a .npy keypoints file (shape: T × 51)
python inference.py --ckpt checkpoints/best_model.pt --npy path/to/kp.npy

# From a video file (requires mediapipe)
pip install mediapipe opencv-python
python inference.py --ckpt checkpoints/best_model.pt --video path/to/video.mp4
```

---

## What Gets Saved

| File                              | Description                              |
|-----------------------------------|------------------------------------------|
| `checkpoints/best_model.pt`       | Best model (lowest val loss) — KEEP THIS |
| `checkpoints/latest_model.pt`     | Last epoch (for resuming)                |
| `checkpoints/epoch_XXXX.pt`       | Snapshot every N epochs                  |
| `checkpoints/normalizer.pkl`      | Mean/std for input normalization         |
| `checkpoints/label_encoder.pkl`   | Exercise class → index mapping           |
| `logs/train.log`                  | Full training log (text)                 |
| `logs/history.json`               | Loss/accuracy per epoch (JSON)           |
| `logs/loss_curves.png`            | Training curves plot                     |
| `logs/test_results.json`          | Final test set metrics                   |

---

## Model Architecture Summary

```
Input: (batch, 60, 51)        ← 60 frames × 17 joints × 3 coords
         │
   LSTM Encoder (2 layers, hidden=256)
         │
   Linear → LayerNorm → Tanh
         │
   Latent Vector (128-dim)
    ┌────┴────┐
    │         │
  Decoder   Classifier MLP
    │         │
(batch,60,51) (batch, N_classes)
```

**Loss = 0.7 × MSE(recon) + 0.3 × CrossEntropy(class)**

---

## Common Errors & Fixes

| Error                              | Fix                                             |
|------------------------------------|-------------------------------------------------|
| `CUDA out of memory`               | Reduce `BATCH_SIZE` in config.py (try 32 or 16) |
| `KeyError: joints_3d`              | Dataset schema changed — check `inspect_dataset()` output in logs |
| `huggingface_hub login required`   | Run `huggingface-cli login` first               |
| `ModuleNotFoundError: mediapipe`   | `pip install mediapipe` (only for inference)    |
| `AMP autocast error`               | Set `USE_AMP = False` in config.py              |

---

## Expected Results (from literature)

- Classification accuracy: **~90–97%** (CNN+LSTM on exercise datasets)
- Reconstruction loss converges within **20–30 epochs**
- Training time: **~2–4 hours** on a single RTX 3090/A100 for 100 epochs

---

*Generated for PES University Capstone PW26_GT_05*
