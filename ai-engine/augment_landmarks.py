"""
Create landmark-level data augmentation for V-Sign training CSVs.

Input:
    data_extracted/<label>.csv

Output:
    data_augmented/<label>.csv

The script keeps the same CSV schema: video_id + 258 features + label.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from model_v2 import RAW_FEATURE_SIZE, resample_sequence


POSE_VISIBILITY_INDICES = set(range(3, 132, 4))
COORDINATE_INDICES = np.array([i for i in range(RAW_FEATURE_SIZE) if i not in POSE_VISIBILITY_INDICES])
LEFT_HAND_SLICE = slice(132, 195)
RIGHT_HAND_SLICE = slice(195, 258)


def list_training_csvs(data_dir: str) -> list[str]:
    return [
        file
        for file in sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if not os.path.basename(file).endswith("_manifest.csv")
        and os.path.basename(file) != "manifest.csv"
    ]


def random_temporal_crop(sequence: np.ndarray, rng: np.random.Generator, min_ratio: float = 0.8) -> np.ndarray:
    if len(sequence) < 8:
        return sequence
    crop_len = int(round(len(sequence) * rng.uniform(min_ratio, 1.0)))
    crop_len = max(5, min(len(sequence), crop_len))
    start = int(rng.integers(0, len(sequence) - crop_len + 1))
    return sequence[start:start + crop_len]


def random_speed_change(sequence: np.ndarray, rng: np.random.Generator, min_factor: float = 0.8, max_factor: float = 1.2):
    if len(sequence) < 3:
        return sequence
    factor = float(rng.uniform(min_factor, max_factor))
    target_len = max(5, int(round(len(sequence) * factor)))
    return resample_sequence(sequence, target_frames=target_len)


def random_drop_frames(sequence: np.ndarray, rng: np.random.Generator, drop_prob: float = 0.08) -> np.ndarray:
    if len(sequence) < 10 or drop_prob <= 0:
        return sequence
    keep_mask = rng.random(len(sequence)) > drop_prob
    if keep_mask.sum() < 5:
        return sequence
    return sequence[keep_mask]


def random_mask_hand(sequence: np.ndarray, rng: np.random.Generator, probability: float = 0.35) -> np.ndarray:
    if len(sequence) < 8 or rng.random() > probability:
        return sequence

    augmented = sequence.copy()
    hand_slice = LEFT_HAND_SLICE if rng.random() < 0.5 else RIGHT_HAND_SLICE
    span = int(rng.integers(2, max(3, min(12, len(sequence) // 3 + 1))))
    start = int(rng.integers(0, len(sequence) - span + 1))
    augmented[start:start + span, hand_slice] = 0.0
    return augmented


def augment_sequence(sequence: np.ndarray, rng: np.random.Generator, noise_std: float, scale_range: float) -> np.ndarray:
    augmented = sequence.astype(np.float32).copy()

    scale = float(rng.uniform(1.0 - scale_range, 1.0 + scale_range))
    augmented[:, COORDINATE_INDICES] *= scale

    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=augmented[:, COORDINATE_INDICES].shape).astype(np.float32)
        augmented[:, COORDINATE_INDICES] += noise

    augmented = random_temporal_crop(augmented, rng)
    augmented = random_speed_change(augmented, rng)
    augmented = random_drop_frames(augmented, rng)
    augmented = random_mask_hand(augmented, rng)
    return augmented.astype(np.float32)


def sequence_to_rows(video_id: str, label: str, sequence: np.ndarray) -> list[list]:
    return [[video_id] + frame.astype(float).tolist() + [label] for frame in sequence]


def load_split_map(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    split_path = Path(path)
    if not split_path.exists():
        print(f"[WARN] Split manifest not found, skipping split output: {split_path}")
        return {}
    df = pd.read_csv(split_path)
    if "video_id" not in df.columns or "split" not in df.columns:
        print(f"[WARN] Split manifest must contain video_id and split columns: {split_path}")
        return {}
    split_map = {}
    for _, row in df.iterrows():
        split_map[str(row["video_id"])] = {
            "split": str(row["split"]),
            "group_id": str(row["group_id"]) if "group_id" in df.columns else "",
            "label": str(row["label"]) if "label" in df.columns else "",
        }
    return split_map


def add_split_row(split_rows: list[dict], split_map: dict[str, dict], source_video_id: str, new_video_id: str, label: str):
    if not split_map:
        return
    split_info = split_map.get(str(source_video_id))
    if not split_info:
        return
    split_rows.append(
        {
            "video_id": new_video_id,
            "label": label,
            "group_id": split_info.get("group_id", ""),
            "split": split_info["split"],
        }
    )


def process_csv(
    file: str,
    output_dir: Path,
    copies: int,
    noise_std: float,
    scale_range: float,
    rng,
    split_map: dict[str, dict],
    split_rows: list[dict],
):
    df = pd.read_csv(file)
    if df.empty or "video_id" not in df.columns or "label" not in df.columns:
        print(f"[WARN] Skipping non-training CSV: {file}")
        return

    feature_cols = [c for c in df.columns if c not in ["video_id", "label"]]
    if len(feature_cols) != RAW_FEATURE_SIZE:
        print(f"[WARN] Skipping {file}: expected {RAW_FEATURE_SIZE} features, got {len(feature_cols)}")
        return

    rows: list[list] = []
    for video_id, group in df.groupby("video_id", sort=False):
        label = str(group["label"].iloc[0])
        sequence = group[feature_cols].to_numpy(dtype=np.float32)

        original_aug_id = f"{video_id}_orig"
        rows.extend(sequence_to_rows(original_aug_id, label, sequence))
        add_split_row(split_rows, split_map, str(video_id), original_aug_id, label)
        for copy_index in range(1, copies + 1):
            augmented = augment_sequence(sequence, rng, noise_std=noise_std, scale_range=scale_range)
            augmented_id = f"{video_id}_aug{copy_index:03d}"
            rows.extend(sequence_to_rows(augmented_id, label, augmented))
            add_split_row(split_rows, split_map, str(video_id), augmented_id, label)

    output_path = output_dir / Path(file).name
    output_df = pd.DataFrame(rows, columns=["video_id"] + feature_cols + ["label"])
    output_df.to_csv(output_path, index=False)
    print(f"Saved {len(output_df)} rows to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Augment V-Sign landmark CSV sequences.")
    parser.add_argument("--input", default="data_extracted", help="Input CSV directory.")
    parser.add_argument("--output", default="data_augmented", help="Output CSV directory.")
    parser.add_argument("--copies", type=int, default=4, help="Augmented copies per original sequence.")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Gaussian noise std for coordinate features.")
    parser.add_argument("--scale-range", type=float, default=0.08, help="Random scale range around 1.0.")
    parser.add_argument("--split-manifest", default=None, help="Optional input split manifest to propagate.")
    parser.add_argument("--split-output", default=None, help="Output split manifest for augmented video_ids.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_files = list_training_csvs(args.input)
    if not input_files:
        print(f"[ERROR] No training CSV files found in {args.input}")
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    split_manifest = args.split_manifest
    if split_manifest is None:
        default_split = Path(args.input) / "split_manifest.csv"
        split_manifest = str(default_split) if default_split.exists() else None
    split_map = load_split_map(split_manifest)
    split_rows: list[dict] = []

    for file in input_files:
        process_csv(
            file,
            output_dir=output_dir,
            copies=args.copies,
            noise_std=args.noise_std,
            scale_range=args.scale_range,
            rng=rng,
            split_map=split_map,
            split_rows=split_rows,
        )

    if split_rows:
        split_output = Path(args.split_output) if args.split_output else output_dir / "split_manifest.csv"
        pd.DataFrame(split_rows).to_csv(split_output, index=False)
        print(f"Saved augmented split manifest to {split_output}")

    print("Augmentation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
