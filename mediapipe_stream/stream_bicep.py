import sys
import argparse
import time
import cv2
import numpy as np
import collections
from pathlib import Path
import math

# Allow importing from parent directory (trained_model)
sys.path.append(str(Path(__file__).parent.parent))

import config
import preprocess
from inference import load_artifacts, predict_from_keypoints

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
FORM_THRESHOLD = 2.0  # Lowered to heavily penalize swinging elbows

# Phase Boundary Angles
# Concentric (Lifting)
C1_TH = 45
C2_TH = 75
C3_TH = 95
# Eccentric (Lowering)
E1_TH = 85
E2_TH = 60
E3_TH = 45

def calculate_flexion_angle(a, b, c):
    """
    Calculate the elbow flexion angle given 3 points: Shoulder (a), Elbow (b), Wrist (c).
    Fully extended (straight arm) ≈ 0 degrees
    Fully flexed (bent arm) ≈ 140-160 degrees
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
        
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    # Clip for floating point errors
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    
    # Regular angle is ~180 when straight. Flexion is 180 - angle.
    flexion = 180.0 - np.degrees(angle)
    return flexion

def evaluate_form(history_buffer, model, mean, std, le_classes, device):
    """
    Evaluates the current rolling buffer of exact SEQ_LEN size.
    """
    if len(history_buffer) < config.SEQ_LEN:
        return None  # Not enough frames yet to evaluate realistically

    frames_arr = np.array(history_buffer)
    sampled_flat = frames_arr.reshape(config.SEQ_LEN, -1)
    
    results = predict_from_keypoints(sampled_flat, model, mean, std, le_classes, device)
    
    if len(results) > 0:
        return results[0] # Returns {"form_error": float, "predicted": str, ...}
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="best_model.pt", help="Checkpoint filename in checkpoints dir")
    parser.add_argument("--video", default="0", help="Path to video file, or 0 for webcam")
    args = parser.parse_args()

    ckpt_path = str(Path(__file__).parent.parent / "checkpoints" / args.ckpt)
    
    try:
        model, mean, std, le_classes, device = load_artifacts(ckpt_path)
        print(f"Loaded LSTM Model from {ckpt_path}")
    except Exception as e:
        print(f"Failed to load checkpoint '{ckpt_path}': {e}")
        return

    preprocess.ensure_mediapipe_model()
    
    # Base Options
    asset_path = str(preprocess.MODEL_ASSET_PATH)
    try:
        base_options = preprocess.python.BaseOptions(
            model_asset_path=asset_path,
            delegate=preprocess.python.BaseOptions.Delegate.GPU
        )
        options = preprocess.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=preprocess.vision.RunningMode.IMAGE,
            output_segmentation_masks=False,
        )
        detector = preprocess.vision.PoseLandmarker.create_from_options(options)
    except Exception:
        print("GPU Delegate failed, using CPU...")
        base_options = preprocess.python.BaseOptions(
            model_asset_path=asset_path,
            delegate=preprocess.python.BaseOptions.Delegate.CPU
        )
        options = preprocess.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=preprocess.vision.RunningMode.IMAGE,
            output_segmentation_masks=False,
        )
        detector = preprocess.vision.PoseLandmarker.create_from_options(options)

    video_source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(video_source)
    
    # State tracking
    state = "idle"
    rep_count = 0
    history_buffer = collections.deque(maxlen=config.SEQ_LEN)
    
    # Display variables
    last_status = "Waiting..."
    warning_status = ""
    error_display_frames = 0
    
    print("Starting Stream... Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if isinstance(video_source, int):
            frame = cv2.flip(frame, 1)

        # Preprocess frame for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = preprocess.mp.Image(image_format=preprocess.mp.ImageFormat.SRGB, data=rgb)
        
        results = detector.detect(mp_image)
        
        # We need mediapipe_to_h36m which expects results.pose_world_landmarks[0]
        if results.pose_world_landmarks:
            landmarks = results.pose_world_landmarks[0]
            kp = preprocess.mediapipe_to_h36m(landmarks)
            
            # Continuously append actual frame to rolling history
            history_buffer.append(kp)
            
            # Draw tracking lines (BOTH ARMS)
            if results.pose_landmarks:
                px_landmarks = results.pose_landmarks[0]
                h, w, c = frame.shape
                
                # Right Arm: Shoulder=12, Elbow=14, Wrist=16
                rs = (int(px_landmarks[12].x * w), int(px_landmarks[12].y * h))
                re = (int(px_landmarks[14].x * w), int(px_landmarks[14].y * h))
                rw = (int(px_landmarks[16].x * w), int(px_landmarks[16].y * h))
                
                # Left Arm: Shoulder=11, Elbow=13, Wrist=15
                ls = (int(px_landmarks[11].x * w), int(px_landmarks[11].y * h))
                le = (int(px_landmarks[13].x * w), int(px_landmarks[13].y * h))
                lw = (int(px_landmarks[15].x * w), int(px_landmarks[15].y * h))
                
                # Draw Right Arm (Blue)
                cv2.circle(frame, rs, 5, (255, 0, 0), -1)
                cv2.circle(frame, re, 5, (255, 0, 0), -1)
                cv2.circle(frame, rw, 5, (255, 0, 0), -1)
                cv2.line(frame, rs, re, (255, 0, 0), 2)
                cv2.line(frame, re, rw, (255, 0, 0), 2)
                
                # Draw Left Arm (Red)
                cv2.circle(frame, ls, 5, (0, 0, 255), -1)
                cv2.circle(frame, le, 5, (0, 0, 255), -1)
                cv2.circle(frame, lw, 5, (0, 0, 255), -1)
                cv2.line(frame, ls, le, (0, 0, 255), 2)
                cv2.line(frame, le, lw, (0, 0, 255), 2)

            # H36M Format: Left arm=(11, 12, 13), Right arm=(14, 15, 16)
            l_sho, l_elb, l_wri = kp[11], kp[12], kp[13]
            r_sho, r_elb, r_wri = kp[14], kp[15], kp[16]
            
            l_angle = calculate_flexion_angle(l_sho, l_elb, l_wri)
            r_angle = calculate_flexion_angle(r_sho, r_elb, r_wri)
            
            # Use the arm that is currently more flexed (higher angle) during the active workout
            # Or default to right arm if idle
            if state != "idle":
                # Once we start a rep, keep tracking the arm that is moving
                # For simplicity here, track the angle that is largest (most bent)
                angle = max(l_angle, r_angle)
            else:
                # If idle, listen to whatever arm starts moving first
                angle = max(l_angle, r_angle)
            
            # --- 6-Phase State Machine ---
            check_phase = False
            phase_name = ""
            
            if state == "idle" and angle >= C1_TH:
                state = "c1"
                check_phase = True
                phase_name = "Start Lift"
            elif state == "c1" and angle >= C2_TH:
                state = "c2"
                check_phase = True
                phase_name = "Mid Lift"
            elif state == "c2" and angle >= C3_TH:
                state = "c3"
                check_phase = True
                phase_name = "Peak Lift"
            elif state == "c3" and angle <= E1_TH:
                state = "e1"
                check_phase = True
                phase_name = "Start Drop"
            elif state == "e1" and angle <= E2_TH:
                state = "e2"
                check_phase = True
                phase_name = "Mid Drop"
            elif state == "e2" and angle <= E3_TH:
                state = "idle"
                check_phase = True
                phase_name = "Full Extension"
                
            # Abort rep if they drop halfway through concentric
            if state in ["c1", "c2"] and angle < C1_TH - 10:
                state = "idle"
                last_status = "Rep aborted (Dropped early)"
                
            # If crossed a boundary, validate form instantly
            if check_phase:
                res = evaluate_form(history_buffer, model, mean, std, le_classes, device)
                if res is not None:
                    err = res["form_error"]
                    pred_class = res["predicted"]
                    
                    # PRINT TO TERMINAL so you can see the backend working!
                    print(f"[LSTM Check] Phase: {phase_name.ljust(15)} | Predicted: {pred_class} | Form Error: {err:.2f}")
                    
                    if err <= FORM_THRESHOLD:
                        last_status = f"{phase_name} | OK ({err:.2f})"
                        
                        # Only increment rep if we reached the final phase perfectly
                        if state == "idle":
                            rep_count += 1
                            last_status = f"Rep Complete! | OK ({err:.2f})"
                    else:
                        # Violation!
                        warning_status = f"FORM ERROR at {phase_name}! ({err:.2f})"
                        # PRINT TO TERMINAL 
                        print(f"   -> REP ABORTED! Form Error {err:.2f} > Threshold {FORM_THRESHOLD}")
                        
                        error_display_frames = 60 # Show error for next ~2 seconds
                        state = "idle" # Force reset rep logic
                        last_status = "Waiting to restart rep..."
                else:
                    # Buffer not full yet
                    if state == "idle":
                        rep_count += 1
            
            # Display logic
            cv2.putText(frame, f"Angle: {int(angle)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"State: {state.upper()}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Reps: {rep_count}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            # Status Text
            if error_display_frames > 0:
                cv2.putText(frame, warning_status, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                error_display_frames -= 1
            else:
                color = (0, 255, 0) if "OK" in last_status else (255, 255, 0)
                cv2.putText(frame, last_status, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
        cv2.imshow('6-Phase Bicep Curl', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
