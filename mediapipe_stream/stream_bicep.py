import sys
import argparse
import time
import cv2
import numpy as np
import collections
from pathlib import Path
import math

sys.path.append(str(Path(__file__).parent.parent))

import config
import preprocess
from inference import load_artifacts, predict_from_keypoints

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

# ── Form Error Thresholds (autoencoder MSE reconstruction loss) ──
# Separate thresholds for concentric (up) and eccentric (down) phases.
UP_FORM_THRESHOLD = 1.25
DOWN_FORM_THRESHOLD = 3.00

# ── Classes the model is allowed to PASS as "correct bicep curl" ──
# Any prediction outside this set = automatic form fail regardless of error score
VALID_BICEP_CLASSES = {
    "bicep_curl",
    "bicep_curls",
    "dumbbell_curl",
    "dumbbell_bicep_curl",
    "hammer_curl",
    "barbell_curl",
    "barbell_bicep_curl",
    "concentration_curl",
}

# Keep wrong-move gate enabled, but avoid single-frame false aborts.
CLASS_STRICT_CONFIDENCE = 0.80
MIN_CLASS_VOTES_PER_REP = 2
WRONG_MOVE_RATIO_TO_ABORT = 0.75
CLASS_ABORT_MIN_AVG_ERROR = 1.35

# ── Elbow Flare Hard Check ──
# Maximum allowed horizontal distance between elbow and hip (in world coords, metres)
# A correct curl keeps elbows tucked close to the torso.
# If elbow drifts more than this from the hip, it's a flare violation.
ELBOW_FLARE_THRESHOLD = 0.24   # ~24 cm in world space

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

    cosine_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    flexion = 180.0 - np.degrees(angle)
    return flexion


def check_elbow_flare(kp):
    """
    Geometric hard-check for elbow flaring.
    Uses H36M world keypoints:
      Left:  hip=6, elbow=12   Right: hip=1, elbow=15
    Returns (flaring: bool, flare_amount: float)
    Flare amount = max horizontal (x-axis) distance of elbow from hip.
    """
    # H36M indices: left_hip=6, right_hip=1, left_elbow=12, right_elbow=15
    # (These are world-space 3D coords in metres from mediapipe_to_h36m)
    l_hip  = np.array(kp[6][:2])   # x, y
    r_hip  = np.array(kp[1][:2])
    l_elbow = np.array(kp[12][:2])
    r_elbow = np.array(kp[15][:2])

    # Horizontal distance from elbow to same-side hip (x only)
    l_flare = abs(float(l_elbow[0]) - float(l_hip[0]))
    r_flare = abs(float(r_elbow[0]) - float(r_hip[0]))
    max_flare = max(l_flare, r_flare)

    return max_flare > ELBOW_FLARE_THRESHOLD, max_flare


def evaluate_form(history_buffer, model, mean, std, le_classes, device):
    """
    Evaluates the current rolling buffer.
    Returns dict with form_error, predicted, and passes: bool
    """
    if len(history_buffer) < config.SEQ_LEN:
        return None

    frames_arr = np.array(history_buffer)
    sampled_flat = frames_arr.reshape(config.SEQ_LEN, -1)

    results = predict_from_keypoints(sampled_flat, model, mean, std, le_classes, device)

    if len(results) > 0:
        return results[0]
    return None


def draw_text_with_bg(frame, text, pos, font_scale=0.8, thickness=2,
                       text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    """Draw text with a filled background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="best_model.pt", help="Checkpoint filename in checkpoints dir")
    parser.add_argument("--video", default="0", help="Path to video file, or 0 for webcam")
    args = parser.parse_args()

    ckpt_path = str(Path(__file__).parent.parent / "checkpoints" / args.ckpt)

    try:
        model, mean, std, le_classes, device = load_artifacts(ckpt_path)
        print(f"Loaded LSTM Model from {ckpt_path}")
        print(f"Known classes: {list(le_classes)}")
    except Exception as e:
        print(f"Failed to load checkpoint '{ckpt_path}': {e}")
        return

    preprocess.ensure_mediapipe_model()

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

    # ── State tracking ──
    state = "idle"
    rep_count = 0
    history_buffer = collections.deque(maxlen=config.SEQ_LEN)

    # Persistent flare tracking across frames (for display)
    flare_violation_active = False
    flare_display_frames = 0

    # Display variables
    last_status = "Waiting..."
    warning_status = ""
    error_display_frames = 0
    last_form_error = 0.0
    last_predicted = ""

    # Per-rep violation accumulator: if ANY phase in this rep flares, abort at end
    rep_has_flare = False
    rep_has_model_error = False
    class_votes_total = 0
    class_votes_wrong = 0
    rep_error_sum = 0.0
    rep_error_count = 0

    print("Starting Stream... Press 'q' to quit.")
    print(f"  UP_FORM_THRESHOLD   = {UP_FORM_THRESHOLD}")
    print(f"  DOWN_FORM_THRESHOLD = {DOWN_FORM_THRESHOLD}")
    print(f"  ELBOW_FLARE_THRESH  = {ELBOW_FLARE_THRESHOLD} m")
    print(f"  VALID_CLASSES       = {VALID_BICEP_CLASSES}")

    # ── MediaPipe connection pairs for manual drawing ──
    POSE_CONNECTIONS = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28),
        (27, 29), (29, 31), (28, 30), (30, 32),
        (0, 1),  (1, 2),   (2, 3),   (3, 7),
        (0, 4),  (4, 5),   (5, 6),   (6, 8),
        (9, 10),
    ]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if isinstance(video_source, int):
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = preprocess.mp.Image(image_format=preprocess.mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        # ── Determine overall form status for border color ──
        # Red border = form violation active, Green = all OK
        border_color = (0, 255, 0)  # default green

        if results.pose_world_landmarks:
            landmarks = results.pose_world_landmarks[0]
            kp = preprocess.mediapipe_to_h36m(landmarks)

            history_buffer.append(kp)

            if results.pose_landmarks:
                px_landmarks = results.pose_landmarks[0]
                h, w, _ = frame.shape

                # Draw full skeleton (cyan connections, green dots)
                for start_idx, end_idx in POSE_CONNECTIONS:
                    s = px_landmarks[start_idx]
                    e = px_landmarks[end_idx]
                    if s.visibility > 0.5 and e.visibility > 0.5:
                        sx, sy = int(s.x * w), int(s.y * h)
                        ex, ey = int(e.x * w), int(e.y * h)
                        cv2.line(frame, (sx, sy), (ex, ey), (0, 255, 255), 2)
                for lm in px_landmarks:
                    if lm.visibility > 0.5:
                        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)

                # Right Arm: Shoulder=12, Elbow=14, Wrist=16
                rs  = (int(px_landmarks[12].x * w), int(px_landmarks[12].y * h))
                re  = (int(px_landmarks[14].x * w), int(px_landmarks[14].y * h))
                rw  = (int(px_landmarks[16].x * w), int(px_landmarks[16].y * h))

                # Left Arm: Shoulder=11, Elbow=13, Wrist=15
                ls    = (int(px_landmarks[11].x * w), int(px_landmarks[11].y * h))
                le_pt = (int(px_landmarks[13].x * w), int(px_landmarks[13].y * h))
                lw    = (int(px_landmarks[15].x * w), int(px_landmarks[15].y * h))

                # Draw Right Arm (Blue overlay)
                for pt in [rs, re, rw]:
                    cv2.circle(frame, pt, 6, (255, 0, 0), -1)
                cv2.line(frame, rs, re, (255, 0, 0), 2)
                cv2.line(frame, re, rw, (255, 0, 0), 2)

                # Draw Left Arm (Red overlay)
                for pt in [ls, le_pt, lw]:
                    cv2.circle(frame, pt, 6, (0, 0, 255), -1)
                cv2.line(frame, ls, le_pt, (0, 0, 255), 2)
                cv2.line(frame, le_pt, lw, (0, 0, 255), 2)

            # ── H36M world keypoints for angle + flare checks ──
            # H36M: left arm = joints 11,12,13  right arm = 14,15,16
            l_sho, l_elb, l_wri = kp[11], kp[12], kp[13]
            r_sho, r_elb, r_wri = kp[14], kp[15], kp[16]

            l_angle = calculate_flexion_angle(l_sho, l_elb, l_wri)
            r_angle = calculate_flexion_angle(r_sho, r_elb, r_wri)
            angle = max(l_angle, r_angle)

            # ── ELBOW FLARE CHECK (every frame) ──
            is_flaring, flare_amount = check_elbow_flare(kp)

            if is_flaring:
                rep_has_flare = True
                flare_display_frames = 45  # show warning for ~1.5 sec

            if flare_display_frames > 0:
                flare_display_frames -= 1
                border_color = (0, 0, 255)

            # ── 6-Phase State Machine ──
            check_phase = False
            phase_name = ""

            if state == "idle" and angle >= C1_TH:
                state = "c1"
                rep_has_flare = False      # reset per-rep violation flags
                rep_has_model_error = False
                class_votes_total = 0
                class_votes_wrong = 0
                rep_error_sum = 0.0
                rep_error_count = 0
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

            # Abort rep if arm drops too early
            if state in ["c1", "c2"] and angle < C1_TH - 10:
                state = "idle"
                last_status = "Rep aborted (dropped early)"
                rep_has_flare = False
                rep_has_model_error = False
                class_votes_total = 0
                class_votes_wrong = 0
                rep_error_sum = 0.0
                rep_error_count = 0

            # ── Phase-boundary form evaluation ──
            if check_phase:
                res = evaluate_form(history_buffer, model, mean, std, le_classes, device)

                if res is not None:
                    err = res["form_error"]
                    pred_class = res["predicted"]
                    pred_conf = float(res.get("confidence", 1.0))
                    last_form_error = err
                    last_predicted = pred_class
                    rep_error_sum += err
                    rep_error_count += 1

                    print(f"[LSTM] Phase: {phase_name.ljust(15)} | "
                          f"Predicted: {pred_class} | Error: {err:.4f} | "
                          f"Flare: {rep_has_flare}")

                    # ── THREE-GATE PASS/FAIL ──
                    # Gate 1: Model error must be below phase threshold
                    if phase_name in ["Start Lift", "Mid Lift", "Peak Lift"]:
                        phase_threshold = UP_FORM_THRESHOLD
                    else:
                        phase_threshold = DOWN_FORM_THRESHOLD
                    gate_error = err <= phase_threshold

                    # Gate 2: Wrong-move check kept ON, but decided at rep level.
                    # We collect high-confidence class votes across phases and only
                    # evaluate class failure at Full Extension.
                    raw_class_ok = pred_class.lower() in VALID_BICEP_CLASSES
                    if pred_conf >= CLASS_STRICT_CONFIDENCE:
                        class_votes_total += 1
                        if not raw_class_ok:
                            class_votes_wrong += 1

                    class_fail = False
                    if phase_name == "Full Extension" and class_votes_total >= MIN_CLASS_VOTES_PER_REP:
                        wrong_ratio = class_votes_wrong / max(1, class_votes_total)
                        rep_avg_error = rep_error_sum / max(1, rep_error_count)
                        class_fail = (
                            wrong_ratio >= WRONG_MOVE_RATIO_TO_ABORT
                            and rep_avg_error >= CLASS_ABORT_MIN_AVG_ERROR
                        )

                    gate_class = not class_fail

                    # Gate 3: No elbow flare detected this rep
                    gate_flare = not rep_has_flare

                    all_pass = gate_error and gate_class and gate_flare

                    if all_pass:
                        last_status = f"{phase_name} | OK ({err:.2f})"
                        if state == "idle":
                            rep_count += 1
                            last_status = f"Rep Complete! | OK ({err:.2f})"
                            class_votes_total = 0
                            class_votes_wrong = 0
                            rep_error_sum = 0.0
                            rep_error_count = 0
                            print(f"   -> REP {rep_count} COMPLETE!")
                    else:
                        # Build a descriptive failure reason
                        reasons = []
                        if not gate_error:
                            reasons.append(f"Error {err:.2f}>{phase_threshold:.2f}")
                        if not gate_class:
                            reasons.append(
                                f"Wrong move (votes: {class_votes_wrong}/{class_votes_total})"
                            )
                        if not gate_flare:
                            reasons.append("Elbows flaring out!")

                        reason_str = " | ".join(reasons)
                        warning_status = f"FORM ERROR: {reason_str}"
                        error_display_frames = 90   # ~3 seconds
                        border_color = (0, 0, 255)
                        state = "idle"
                        rep_has_flare = False
                        rep_has_model_error = False
                        class_votes_total = 0
                        class_votes_wrong = 0
                        rep_error_sum = 0.0
                        rep_error_count = 0
                        last_status = "Fix form & restart rep"
                        print(f"   -> REP ABORTED! {reason_str}")

                else:
                    # Buffer not full — give benefit of the doubt on idle completion only
                    if state == "idle":
                        rep_count += 1

            # ── Draw border to signal form state ──
            if error_display_frames > 0:
                border_color = (0, 0, 255)

            bw = 8
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), border_color, bw)

            # ── HUD Overlay ──
            y = 35
            draw_text_with_bg(frame, f"Angle: {int(angle)}", (10, y),
                               text_color=(255, 255, 255), bg_color=(30, 30, 30))
            y += 40
            draw_text_with_bg(frame, f"State: {state.upper()}", (10, y),
                               text_color=(255, 255, 255), bg_color=(30, 30, 30))
            y += 40
            draw_text_with_bg(frame, f"Reps: {rep_count}", (10, y),
                               font_scale=1.2, text_color=(0, 255, 0), bg_color=(30, 30, 30))
            y += 50

            # Flare indicator
            if flare_display_frames > 0:
                draw_text_with_bg(frame, f"ELBOWS FLARING! ({flare_amount:.2f}m)", (10, y),
                                   text_color=(0, 0, 255), bg_color=(255, 255, 200))
                y += 38

            # Main status / error message
            if error_display_frames > 0:
                draw_text_with_bg(frame, warning_status, (10, y),
                                   text_color=(255, 255, 255), bg_color=(0, 0, 200))
                error_display_frames -= 1
            else:
                color = (0, 255, 0) if "OK" in last_status or "Complete" in last_status else (255, 200, 0)
                draw_text_with_bg(frame, last_status, (10, y),
                                   text_color=color, bg_color=(30, 30, 30))

            # Small debug line at bottom: predicted class + error
            if last_predicted:
                debug = f"Model: {last_predicted} | Err: {last_form_error:.3f}"
                cv2.putText(frame, debug, (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        cv2.imshow('6-Phase Bicep Curl Trainer', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()