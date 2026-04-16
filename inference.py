"""
inference.py
------------
Load a trained checkpoint and run inference on a new video or
on a numpy keypoint array.

Usage:
    python inference.py --video path/to/video.mp4 --ckpt checkpoints/best_model.pt
    python inference.py --npy   path/to/keypoints.npy  --ckpt checkpoints/best_model.pt
"""

import argparse
import pickle
import numpy as np
import torch
from pathlib import Path

import config
from model import build_model
from utils import get_device, load_checkpoint

def load_artifacts(ckpt_path: str):
    """Load model + normalizer + label encoder from checkpoint dir."""
    device = get_device()

    # ── load checkpoint ─────────────────────────────────────────
    state      = torch.load(ckpt_path, map_location=device)
    num_classes = state["num_classes"]
    le_classes  = state["label_classes"]

    model = build_model(num_classes)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    # ── load normalizer ─────────────────────────────────────────
    norm_path  = ckpt_path.replace("best_model.pt", "").replace(
        "latest_model.pt", ""
    )
    norm_file  = f"{config.CHECKPOINT_DIR}/normalizer.pkl"
    with open(norm_file, "rb") as f:
        norm_data  = pickle.load(f)
    mean, std = norm_data["mean"], norm_data["std"]

    return model, mean, std, le_classes, device

def predict_from_keypoints(keypoints: np.ndarray,
                            model, mean, std, le_classes, device):
    """
    keypoints : np.ndarray  shape (T, NUM_JOINTS*3)
    Returns list of (window_idx, predicted_exercise, confidence)
    """
    results = []
    T = keypoints.shape[0]

    for start in range(0, T - config.SEQ_LEN + 1, config.STEP_SIZE):
        window = keypoints[start : start + config.SEQ_LEN]
        # normalize
        window = (window - mean) / std
        tensor = torch.tensor(window, dtype=torch.float32) \
                      .unsqueeze(0).to(device)             # (1, T, F)

        with torch.no_grad():
            outputs = model(tensor)
            logits = outputs["logits"]
            probs  = torch.softmax(logits, dim=-1)
            pred   = probs.argmax(-1).item()
            conf   = probs[0, pred].item()
            
            # The autoencoder's "Reconstruction Loss" acts as our anomaly/form-check detector
            recon = outputs["reconstructed"]
            import torch.nn.functional as F
            form_error = F.mse_loss(recon, tensor).item()

        results.append({
            "window_start" : start,
            "predicted"    : le_classes[pred],
            "confidence"   : round(conf, 4),
            "form_error"   : round(form_error, 4)
        })

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",  required=True, help="Path to best_model.pt")
    parser.add_argument("--npy",   default=None,  help="Path to .npy keypoints file")
    parser.add_argument("--video", default=None,  help="Path to video (needs MediaPipe)")
    args = parser.parse_args()

    model, mean, std, le_classes, device = load_artifacts(args.ckpt)
    print(f"Model loaded. Classes: {le_classes}")

    if args.npy:
        kp = np.load(args.npy).astype(np.float32)
        print(f"Keypoints shape: {kp.shape}")
        
        # Flatten shape (T, 17, 3) to (T, 51) if needed
        if len(kp.shape) == 3:
            kp = kp.reshape(kp.shape[0], -1)
            
        results = predict_from_keypoints(kp, model, mean, std, le_classes, device)
        for r in results:
            # We add Form Error to the console output!
            print(f"  Window {r['window_start']:4d} -> {r['predicted']}"
                  f"  (conf: {r['confidence']:.2%})  | Form Error: {r['form_error']:.4f}")

    elif args.video:
        try:
            import cv2
            import preprocess
        except ImportError:
            print("Install mediapipe and opencv-python for video inference.")
            return

        print(f"Extracting keypoints from {args.video} using Tasks API...")
        preprocess.ensure_mediapipe_model()
        
        asset_path = str(preprocess.MODEL_ASSET_PATH)
        base_options = preprocess.python.BaseOptions(model_asset_path=asset_path)
        options = preprocess.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=preprocess.vision.RunningMode.VIDEO,
            output_segmentation_masks=False,
        )
        
        try:
            with preprocess.vision.PoseLandmarker.create_from_options(options) as detector:
                kp_array = preprocess.extract_keypoints_from_video(args.video, detector)
        except Exception as e:
            print(f"Failed to run pose landmarker: {e}")
            return
            
        if kp_array is None:
            print("No valid sequences found in video.")
            return

        print(f"Keypoints extracted: shape {kp_array.shape}")
        
        kp_flat = kp_array.reshape(kp_array.shape[0], -1) # Flatten (T, 17, 3) to (T, 51)
        results = predict_from_keypoints(kp_flat, model, mean, std, le_classes, device)
        
        for r in results:
            # We add Form Error to the console output!
            print(f"  Window {r['window_start']:4d} -> {r['predicted']}"
                  f"  (conf: {r['confidence']:.2%})  | Form Error: {r['form_error']:.4f}")
    else:
        print("Provide --npy or --video argument.")

if __name__ == "__main__":
    main()
