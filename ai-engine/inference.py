"""
Realtime webcam inference for V-Sign model v2.
"""

from __future__ import annotations

import json
import time
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from feature_engineering import normalize_landmarks
from model_v2 import DEFAULT_TARGET_FRAMES, SignLanguageBranchBiLSTMAttention, prepare_sequence


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sign_language_cnn_lstm.pth"
CLASSES_PATH = MODEL_DIR / "classes.npy"
CONFIG_PATH = MODEL_DIR / "model_config.json"

STATE_IDLE = "IDLE"
STATE_COLLECTING = "COLLECTING"
STATE_COOLDOWN = "COOLDOWN"

MIN_FRAMES_TO_PREDICT = 15
NO_HAND_PATIENCE = 10
COOLDOWN_DURATION = 2.0
CONFIDENCE_THRESHOLD = 0.6


mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def load_model_config() -> dict:
    config = {
        "architecture": "branch_bilstm_attention_v2",
        "target_frames": DEFAULT_TARGET_FRAMES,
        "include_velocity": True,
    }
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config.update(json.load(file))
    return config


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    config = load_model_config()

    model = SignLanguageBranchBiLSTMAttention(
        num_classes=len(classes),
        include_velocity=bool(config.get("include_velocity", True)),
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    print(f"Model loaded: {config.get('architecture')} | target_frames={config.get('target_frames')}")
    print(f"Device: {device} | Classes: {classes}")
    return model, classes, config, device


def empty_prev_landmarks() -> dict[str, list[float]]:
    return {"pose": [0.0] * 132, "left": [0.0] * 63, "right": [0.0] * 63}


def extract_landmarks_from_frame(results, prev_landmarks: dict[str, list[float]]) -> tuple[list[float], bool]:
    landmarks: list[float] = []

    if results.pose_landmarks:
        pose = [
            value
            for landmark in results.pose_landmarks.landmark
            for value in (landmark.x, landmark.y, landmark.z, landmark.visibility)
        ]
        prev_landmarks["pose"] = pose
    else:
        pose = prev_landmarks["pose"]
    landmarks.extend(pose)

    if results.left_hand_landmarks:
        left = [
            value
            for landmark in results.left_hand_landmarks.landmark
            for value in (landmark.x, landmark.y, landmark.z)
        ]
        prev_landmarks["left"] = left
    else:
        left = prev_landmarks["left"]
    landmarks.extend(left)

    if results.right_hand_landmarks:
        right = [
            value
            for landmark in results.right_hand_landmarks.landmark
            for value in (landmark.x, landmark.y, landmark.z)
        ]
        prev_landmarks["right"] = right
    else:
        right = prev_landmarks["right"]
    landmarks.extend(right)

    hands_detected = bool(results.left_hand_landmarks or results.right_hand_landmarks)
    return landmarks, hands_detected


def apply_ema_smoothing(current: list[float], previous_smoothed: list[float] | None, alpha: float = 0.7):
    if previous_smoothed is None:
        return current
    return [alpha * c + (1.0 - alpha) * p for c, p in zip(current, previous_smoothed)]


def predict_sequence(frame_buffer: list[list[float]], model, classes, config, device):
    prepared = prepare_sequence(
        np.asarray(frame_buffer, dtype=np.float32),
        target_frames=int(config.get("target_frames", DEFAULT_TARGET_FRAMES)),
        include_velocity=bool(config.get("include_velocity", True)),
    )
    input_tensor = torch.tensor(prepared, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1).squeeze(0)
        confidence, predicted = torch.max(probabilities, 0)

    return str(classes[predicted.item()]), float(confidence.item()), probabilities.cpu().numpy()


def configure_camera(cap, width: int, height: int, fps: int) -> None:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def camera_summary(cap) -> str:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    return f"{width}x{height} @ {fps:.1f}fps codec={codec!r}"


def list_cameras(max_index: int, width: int, height: int, fps: int) -> None:
    print("Available cameras:")
    found = False
    for cam_index in range(max_index + 1):
        for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]:
            cap = cv2.VideoCapture(cam_index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            configure_camera(cap, width, height, fps)
            ret, frame = cap.read()
            if ret and frame is not None:
                found = True
                print(f"  index={cam_index} backend={backend_name} actual={camera_summary(cap)} frame={frame.shape[1]}x{frame.shape[0]}")
            cap.release()
    if not found:
        print("  No camera opened.")


def find_camera(camera_index: int | None, width: int, height: int, fps: int, max_index: int):
    indices = [camera_index] if camera_index is not None else list(range(max_index + 1))
    for cam_index in indices:
        for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]:
            cap = cv2.VideoCapture(cam_index, backend)
            if cap.isOpened():
                configure_camera(cap, width, height, fps)
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Camera found at index {cam_index} backend={backend_name} actual={camera_summary(cap)}")
                    return cap
            cap.release()
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Run realtime V-Sign webcam inference.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index. Omit to auto-detect.")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--max-camera-index", type=int, default=6, help="Max camera index to scan.")
    parser.add_argument("--list-cameras", action="store_true", help="List cameras and exit.")
    parser.add_argument("--no-overlay-bar", action="store_true", help="Do not draw the top black status bar.")
    parser.add_argument("--mirror-display", action="store_true", help="Mirror the UI display like a selfie camera.")
    parser.add_argument("--flip-input", action="store_true", help="Flip camera input before MediaPipe if the camera feed is already mirrored.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_cameras:
        list_cameras(args.max_camera_index, args.width, args.height, args.fps)
        return 0

    model, classes, config, device = load_model()
    cap = find_camera(args.camera, args.width, args.height, args.fps, args.max_camera_index)
    if cap is None:
        print("ERROR: No camera found.")
        return 1

    print("\n=== V-Sign AI - Sign Language Recognition ===")
    print("Show hands to start collecting. Put hands down to predict.")
    print("Press Q=Quit, R=Reset\n")

    state = STATE_IDLE
    frame_buffer: list[list[float]] = []
    prev_landmarks = empty_prev_landmarks()
    prev_smoothed = None
    no_hand_counter = 0
    current_prediction = ""
    confidence = 0.0
    cooldown_start = 0.0
    prediction_history: list[str] = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        cv2.namedWindow("V-Sign AI - Sign Language Recognition", cv2.WINDOW_NORMAL)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            if h < 480 or w < 640:
                frame = cv2.resize(frame, (640, 480))

            processing_frame = cv2.flip(frame, 1) if args.flip_input else frame

            image_rgb = cv2.cvtColor(processing_frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            image_rgb.flags.writeable = True

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(processing_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(processing_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(processing_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            display_frame = cv2.flip(processing_frame, 1) if args.mirror_display else processing_frame.copy()

            raw_features, hands_detected = extract_landmarks_from_frame(results, prev_landmarks)
            smoothed = apply_ema_smoothing(raw_features, prev_smoothed, alpha=0.7)
            prev_smoothed = smoothed
            normalized = normalize_landmarks(smoothed).tolist()

            if state == STATE_IDLE:
                current_prediction = ""
                confidence = 0.0
                if hands_detected:
                    state = STATE_COLLECTING
                    frame_buffer = [normalized]
                    no_hand_counter = 0
                    print("[STATE] IDLE -> COLLECTING")

            elif state == STATE_COLLECTING:
                frame_buffer.append(normalized)

                if hands_detected:
                    no_hand_counter = 0
                else:
                    no_hand_counter += 1

                if no_hand_counter >= NO_HAND_PATIENCE and len(frame_buffer) >= MIN_FRAMES_TO_PREDICT:
                    label, confidence, _ = predict_sequence(frame_buffer, model, classes, config, device)
                    if confidence >= CONFIDENCE_THRESHOLD:
                        current_prediction = label
                        prediction_history.append(f"{label} ({confidence:.0%})")
                        prediction_history = prediction_history[-5:]
                        print(f"[PREDICT] {label} ({confidence:.2%}) | frames={len(frame_buffer)}")
                    else:
                        current_prediction = "(?)"
                        print(f"[PREDICT] Low confidence: {confidence:.2%}")

                    state = STATE_COOLDOWN
                    cooldown_start = time.time()
                    frame_buffer = []
                    prev_landmarks = empty_prev_landmarks()
                    prev_smoothed = None

                elif no_hand_counter >= NO_HAND_PATIENCE and len(frame_buffer) < MIN_FRAMES_TO_PREDICT:
                    print(f"[DISCARD] Only {len(frame_buffer)} frames, resetting")
                    state = STATE_IDLE
                    frame_buffer = []
                    prev_landmarks = empty_prev_landmarks()
                    prev_smoothed = None

            elif state == STATE_COOLDOWN:
                if time.time() - cooldown_start >= COOLDOWN_DURATION:
                    state = STATE_IDLE

            h, w, _ = display_frame.shape
            if not args.no_overlay_bar:
                cv2.rectangle(display_frame, (0, 0), (w, 120), (0, 0, 0), -1)

            if state == STATE_IDLE:
                cv2.putText(display_frame, "[IDLE] Show your hands to start", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)
            elif state == STATE_COLLECTING:
                cv2.putText(display_frame, f"[REC] Collecting... ({len(frame_buffer)} frames)", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            elif state == STATE_COOLDOWN:
                if current_prediction and current_prediction != "(?)":
                    cv2.putText(display_frame, f"[RESULT] {current_prediction} ({confidence:.0%})", (10, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    cv2.putText(display_frame, current_prediction, (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                else:
                    cv2.putText(display_frame, "[RESULT] Unknown gesture", (10, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            if prediction_history:
                history_text = "History: " + " | ".join(prediction_history[-3:])
                cv2.putText(display_frame, history_text, (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.putText(display_frame, "Q=Quit | R=Reset", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

            cv2.imshow("V-Sign AI - Sign Language Recognition", display_frame)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                state = STATE_IDLE
                frame_buffer = []
                current_prediction = ""
                confidence = 0.0
                prev_landmarks = empty_prev_landmarks()
                prev_smoothed = None
                print("[RESET] Manual reset")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
