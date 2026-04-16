"""
preprocess.py
-------------
ONE-TIME preprocessing step. Run this BEFORE train.py.

What it does:
  1. Crawls the local "Bicep Curl" (or configured) dataset directory for .mp4 videos.
  2. Downloads the MediaPipe pose_landmarker.task model if missing.
  3. Runs MediaPipe Tasks API on every frame to extract 3D keypoints.
  4. Saves keypoints as .npy files to disk.
  5. Builds a metadata CSV (index of all saved files + labels).

After this runs, train.py reads from .npy files — no re-processing.
"""

import os
import csv
import json
import argparse
import logging
import urllib.request
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

import config

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
KP_DIR       = Path("./data/keypoints")   # where .npy files go
META_CSV     = Path("./data/metadata.csv")
MODEL_ASSET_PATH = Path("./assets/pose_landmarker_full.task")
KP_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("./logs/preprocess.log"),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# MEDIAPIPE MODEL DOWNLOAD
# ─────────────────────────────────────────────────────────────
def ensure_mediapipe_model():
    if not MODEL_ASSET_PATH.exists():
        logger.info(f"Downloading MediaPipe pose landmarker model to {MODEL_ASSET_PATH}...")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
        try:
            urllib.request.urlretrieve(url, str(MODEL_ASSET_PATH))
            logger.info("Download complete.")
        except Exception as e:
            logger.error(f"Failed to download MediaPipe model: {e}")
            raise

# ─────────────────────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────────────────────

def mediapipe_to_h36m(landmarks) -> np.ndarray:
    """
    Convert MediaPipe 33-landmark world coords → 17 H36M joints.
    landmarks: list of NormalizedLandmark objects (each has .x, .y, .z) from tasks API.
    Returns: np.ndarray shape (17, 3)  in meters
    """
    def pt(i): return np.array([landmarks[i].x, landmarks[i].y, landmarks[i].z], dtype=np.float32)

    left_hip  = pt(23); right_hip  = pt(24)
    left_sho  = pt(11); right_sho  = pt(12)

    pelvis  = (left_hip + right_hip) / 2.0
    thorax  = (left_sho + right_sho) / 2.0
    spine   = (pelvis   + thorax)    / 2.0
    neck    = pt(0)    # nose as neck approx
    head    = pt(0)

    joints = np.stack([
        pelvis,           # 0
        pt(24),           # 1 right_hip
        pt(26),           # 2 right_knee
        pt(28),           # 3 right_ankle
        pt(23),           # 4 left_hip
        pt(25),           # 5 left_knee
        pt(27),           # 6 left_ankle
        spine,            # 7
        thorax,           # 8
        neck,             # 9
        head,             # 10
        pt(11),           # 11 left_shoulder
        pt(13),           # 12 left_elbow
        pt(15),           # 13 left_wrist
        pt(12),           # 14 right_shoulder
        pt(14),           # 15 right_elbow
        pt(16),           # 16 right_wrist
    ], axis=0)            # (17, 3)

    return joints

# ─────────────────────────────────────────────────────────────
# VIDEO → KEYPOINTS
# ─────────────────────────────────────────────────────────────

def extract_keypoints_from_video(video_path: str, detector: vision.PoseLandmarker) -> np.ndarray | None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames_kp = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30.0
    
    frame_idx = 0
    
    while True:
        ok, frame = cap.read()
        if not ok:
            break
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Ensure timestamp is strictly increasing for VIDEO mode
        timestamp_ms = int((frame_idx * 1000) / fps)
        
        results = detector.detect_for_video(mp_image, timestamp_ms)

        if results.pose_world_landmarks:
            kp = mediapipe_to_h36m(results.pose_world_landmarks[0])
            frames_kp.append(kp)
        else:
            if frames_kp:
                frames_kp.append(np.zeros_like(frames_kp[-1]))
            else:
                frames_kp.append(np.zeros((17, 3), dtype=np.float32))
                
        frame_idx += 1

    cap.release()

    if len(frames_kp) < config.SEQ_LEN:
        return None

    return np.array(frames_kp, dtype=np.float32)

# ─────────────────────────────────────────────────────────────
# PROCESS ONE SAMPLE
# ─────────────────────────────────────────────────────────────

def process_sample(sample: dict, sample_id: int) -> dict | None:
    video_path = sample["video_path"]
    label = sample["label"]

    npy_path = KP_DIR / f"sample_{sample_id:06d}.npy"
    if npy_path.exists():
        return {
            "sample_id" : sample_id,
            "npy_path"  : str(npy_path),
            "label"     : label,
            "n_frames"  : np.load(str(npy_path)).shape[0],
            "status"    : "cached",
        }

    # Prepare local detector per thread
    try:
        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_ASSET_PATH),
            delegate=python.BaseOptions.Delegate.GPU
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_segmentation_masks=False,
        )
        detector = vision.PoseLandmarker.create_from_options(options)
    except Exception as e:
        # Fallback to CPU delegate if GPU is unsupported (common on Windows Python)
        base_options = python.BaseOptions(
            model_asset_path=str(MODEL_ASSET_PATH),
            delegate=python.BaseOptions.Delegate.CPU
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_segmentation_masks=False,
        )
        detector = vision.PoseLandmarker.create_from_options(options)
    
    try:
        with detector:
            kp = extract_keypoints_from_video(video_path, detector)
            
        if kp is None:
            return None

        np.save(str(npy_path), kp)

        return {
            "sample_id" : sample_id,
            "npy_path"  : str(npy_path),
            "label"     : label,
            "n_frames"  : kp.shape[0],
            "status"    : "processed",
        }

    except Exception as e:
        logger.error(f"Sample {sample_id} failed: {e}\n{traceback.format_exc()}")
        return None

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main(num_workers: int = 2, limit: int = None):
    os.makedirs("./logs", exist_ok=True)
    
    ensure_mediapipe_model()

    logger.info(f"Scanning for videos in {config.DATASET_DIR} ...")
    
    dataset_path = Path(config.DATASET_DIR)
    if not dataset_path.exists():
        logger.error(f"Dataset directory not found: {dataset_path}")
        return
        
    all_samples = []
    for filepath in dataset_path.rglob("*.mp4"):
        label = "unknown"
        meta_path = filepath.parent / "metadata.json"
        
        if meta_path.exists():
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                src_path = meta.get("src_video_full_path", "")
                if src_path:
                    # e.g., ".../videos/65906101/overhead_trap_raises.mp4"
                    # We extract 'overhead_trap_raises' using Path().stem
                    label = Path(src_path).stem
            except Exception as e:
                logger.warning(f"Could not read label from {meta_path}: {e}")
                
        all_samples.append({
            "video_path": str(filepath),
            "label": label
        })
        
    if limit:
        all_samples = all_samples[:limit]

    logger.info(f"Total video samples to process: {len(all_samples)}")

    metadata_rows = []
    failed = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_sample, sample, idx): idx
            for idx, sample in enumerate(all_samples)
        }
        for future in tqdm(as_completed(futures),
                           total=len(futures),
                           desc="Extracting keypoints"):
            result = future.result()
            if result:
                metadata_rows.append(result)
            else:
                failed += 1

    if metadata_rows:
        fieldnames = ["sample_id", "npy_path", "label", "n_frames", "status"]
        with open(META_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metadata_rows)

    logger.info("=" * 60)
    logger.info("Preprocessing complete!")
    logger.info(f"  Processed : {len(metadata_rows)}")
    logger.info(f"  Failed    : {failed}")
    logger.info(f"  Metadata  : {META_CSV}")
    logger.info(f"  Keypoints : {KP_DIR}")
    logger.info("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess local videos → keypoints .npy files"
    )
    parser.add_argument(
        "--workers", type=int, default=2,
        help="Parallel processing threads (default: 2).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only first N samples (for testing).",
    )
    args = parser.parse_args()
    main(num_workers=args.workers, limit=args.limit)
