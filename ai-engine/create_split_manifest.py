"""
Create train/val/test split manifest from extracted feature manifest.

Default input:
    data_extracted/features_manifest.csv

Output:
    data_extracted/split_manifest.csv

The script groups clips before splitting. By default it derives a group id from
source_path by removing the trailing _seqNNN suffix, so repeated clips cut from
the same raw video stay in the same split.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def derive_group_id(row: pd.Series, group_column: str | None) -> str:
    if group_column and group_column in row and pd.notna(row[group_column]):
        return str(row[group_column])

    source = str(row.get("source_path", row.get("video_id", "")))
    stem = Path(source).stem
    stem = re.sub(r"[_-]seq\d+$", "", stem, flags=re.IGNORECASE)
    return stem or str(row["video_id"])


def assign_splits(groups: list[str], train_ratio: float, val_ratio: float, rng) -> dict[str, str]:
    shuffled = list(groups)
    rng.shuffle(shuffled)
    total = len(shuffled)

    if total == 1:
        return {shuffled[0]: "train"}
    if total == 2:
        return {shuffled[0]: "train", shuffled[1]: "val"}

    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio)))
    if train_count + val_count >= total:
        val_count = max(1, total - train_count - 1)
    test_count = total - train_count - val_count
    if test_count < 1:
        test_count = 1
        train_count = max(1, total - val_count - test_count)

    split_map = {}
    for group in shuffled[:train_count]:
        split_map[group] = "train"
    for group in shuffled[train_count:train_count + val_count]:
        split_map[group] = "val"
    for group in shuffled[train_count + val_count:]:
        split_map[group] = "test"
    return split_map


def parse_args():
    parser = argparse.ArgumentParser(description="Create a grouped split manifest for V-Sign data.")
    parser.add_argument("--manifest", default="data_extracted/features_manifest.csv", help="Feature manifest path.")
    parser.add_argument("--output", default="data_extracted/split_manifest.csv", help="Output split manifest path.")
    parser.add_argument("--group-column", default=None, help="Optional manifest column to group by, e.g. subject/session.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train group ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation group ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"[ERROR] Manifest not found: {manifest_path}")
        return 1

    df = pd.read_csv(manifest_path)
    if "video_id" not in df.columns or "label" not in df.columns:
        print("[ERROR] Manifest must contain video_id and label columns.")
        return 1

    rng = np.random.default_rng(args.seed)
    df["group_id"] = df.apply(lambda row: derive_group_id(row, args.group_column), axis=1)
    df["split"] = "train"

    for label, label_df in df.groupby("label", sort=False):
        groups = sorted(label_df["group_id"].unique().tolist())
        split_map = assign_splits(groups, args.train_ratio, args.val_ratio, rng)
        mask = df["label"] == label
        df.loc[mask, "split"] = df.loc[mask, "group_id"].map(split_map)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[["video_id", "label", "group_id", "split"]].to_csv(output_path, index=False)

    print(f"Saved split manifest: {output_path}")
    print(df.groupby(["label", "split"]).size())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
