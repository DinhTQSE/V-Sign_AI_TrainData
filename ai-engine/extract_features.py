"""
Extract MediaPipe landmarks from gesture clips and save CSV files for training.

Recommended pipeline:
    1. Put long raw videos in raw_videos/
    2. Cut each repeated gesture with manual_video_cutter.py
    3. Run this script on segmented_videos/
    4. Train with train_lstm.py --data-dir data_extracted

Default input:
    segmented_videos/<label>/*.mp4

The extraction pipeline intentionally matches inference.py/api_server.py:
    MediaPipe Holistic -> interpolation from previous frame -> EMA smoothing
    -> Nose-based normalization -> CSV rows.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from feature_engineering import normalize_landmarks


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
mp_holistic = mp.solutions.holistic


def build_columns() -> list[str]:
    columns = ["video_id"]
    for i in range(33):
        columns.extend([f"pose_{i}_x", f"pose_{i}_y", f"pose_{i}_z", f"pose_{i}_vis"])
    for i in range(21):
        columns.extend([f"left_{i}_x", f"left_{i}_y", f"left_{i}_z"])
    for i in range(21):
        columns.extend([f"right_{i}_x", f"right_{i}_y", f"right_{i}_z"])
    columns.append("label")
    return columns


def parse_label_from_filename(path: Path) -> str:
    """
    Parse labels from flat filenames:
        ca_phe_01.mp4        -> ca_phe
        ca_phe_01_seq001.mp4 -> ca_phe
        da-06.mp4            -> da
    """
    stem = re.sub(r"[_-]seq\d+$", "", path.stem, flags=re.IGNORECASE)
    label = re.sub(r"[_-]?\d+$", "", stem).strip("_-")
    return label or path.stem


def discover_videos(input_dir: Path) -> list[tuple[Path, str]]:
    videos: list[tuple[Path, str]] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        if path.parent == input_dir:
            label = parse_label_from_filename(path)
        else:
            label = path.parent.name

        videos.append((path, label))
    return videos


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


def apply_ema_smoothing(
    current: list[float],
    previous_smoothed: list[float] | None,
    alpha: float,
) -> list[float]:
    if previous_smoothed is None:
        return current
    return [alpha * c + (1.0 - alpha) * p for c, p in zip(current, previous_smoothed)]


def process_video(
    video_path: Path,
    label: str,
    alpha: float,
    min_frames: int,
) -> tuple[list[list], dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_id = video_path.stem
    frames_data: list[list] = []
    prev_landmarks = {"pose": [0.0] * 132, "left": [0.0] * 63, "right": [0.0] * 63}
    prev_smoothed: list[float] | None = None
    hands_frame_count = 0
    frame_count = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            raw_features, hands_detected = extract_landmarks_from_frame(results, prev_landmarks)
            smoothed = apply_ema_smoothing(raw_features, prev_smoothed, alpha)
            prev_smoothed = smoothed
            normalized = normalize_landmarks(smoothed).tolist()

            frames_data.append([video_id] + normalized + [label])
            frame_count += 1
            if hands_detected:
                hands_frame_count += 1

    cap.release()

    stats = {
        "video_id": video_id,
        "label": label,
        "source_path": str(video_path),
        "frames": frame_count,
        "hands_detected_frames": hands_frame_count,
    }

    if frame_count < min_frames:
        return [], stats
    return frames_data, stats


def write_manifest(output_dir: Path, stats_rows: list[dict]) -> None:
    manifest_path = output_dir / "features_manifest.csv"
    fieldnames = ["video_id", "label", "source_path", "frames", "hands_detected_frames"]
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract V-Sign MediaPipe landmarks to training CSV files.")
    parser.add_argument(
        "--input",
        default="segmented_videos",
        help="Input video directory. Recommended: segmented_videos/<label>/*.mp4",
    )
    parser.add_argument(
        "--output",
        default="data_extracted",
        help="Output directory for label CSV files.",
    )
    parser.add_argument("--ema-alpha", type=float, default=0.7, help="EMA smoothing alpha.")
    parser.add_argument("--min-frames", type=int, default=5, help="Skip clips shorter than this many frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"[ERROR] Input directory does not exist: {input_dir}")
        print("Run manual_video_cutter.py first, or pass --input raw_videos if each video is one gesture.")
        return 1

    videos = discover_videos(input_dir)
    if not videos:
        print(f"[ERROR] No videos found in {input_dir}")
        return 1

    if input_dir.name == "raw_videos":
        print("[WARN] You are extracting directly from raw_videos.")
        print("[WARN] This is only correct if each raw video contains exactly one complete gesture.")

    print(f"Found {len(videos)} videos in {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"EMA alpha: {args.ema_alpha}")

    columns = build_columns()
    rows_by_label: dict[str, list[list]] = defaultdict(list)
    stats_rows: list[dict] = []

    for index, (video_path, label) in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] Extracting {video_path} -> label={label}")
        try:
            rows, stats = process_video(video_path, label, args.ema_alpha, args.min_frames)
        except Exception as exc:
            print(f"  [ERROR] {exc}")
            continue

        stats_rows.append(stats)
        if not rows:
            print(f"  [SKIP] only {stats['frames']} frames")
            continue

        rows_by_label[label].extend(rows)
        print(f"  frames={stats['frames']} hands_detected={stats['hands_detected_frames']}")

    for label, rows in sorted(rows_by_label.items()):
        csv_path = output_dir / f"{label}.csv"
        df = pd.DataFrame(rows, columns=columns)
        df.to_csv(csv_path, index=False)
        print(f"Saved {len(rows)} rows to {csv_path}")

    write_manifest(output_dir, stats_rows)
    print(f"Saved manifest to {output_dir / 'features_manifest.csv'}")
    print("Feature extraction complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
