"""
Train V-Sign model v2.

Architecture:
    resample sequence -> append velocity -> pose/left/right Conv1D branches
    -> BiLSTM -> temporal attention -> classifier

Input CSV format:
    video_id + 258 normalized landmark columns + label

Recommended:
    python train_lstm.py --data-dir data_extracted --model-dir models
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model_v2 import (
    DEFAULT_TARGET_FRAMES,
    RAW_FEATURE_SIZE,
    SignLanguageBranchBiLSTMAttention,
    prepare_sequence,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

DEFAULT_EXCLUDE_LABELS = ["bundau", "bunmam", "bunngang", "bunoc", "emgai"]


def list_training_csvs(data_dir: str) -> list[str]:
    return [
        file
        for file in sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if not os.path.basename(file).endswith("_manifest.csv")
        and os.path.basename(file) != "manifest.csv"
    ]


def load_sequences(data_dir: str, exclude_labels: set[str] | None = None) -> list[dict]:
    exclude_labels = exclude_labels or set()
    csv_files = list_training_csvs(data_dir)
    if not csv_files:
        print(f"[ERROR] No training CSV files found in {data_dir}.")
        return []

    print(f"Loading data from {len(csv_files)} CSV files...")
    sequences: list[dict] = []

    for file in csv_files:
        df = pd.read_csv(file)
        if df.empty:
            continue
        if "video_id" not in df.columns or "label" not in df.columns:
            print(f"[WARN] Skipping non-training CSV: {file}")
            continue

        feature_cols = [c for c in df.columns if c not in ["video_id", "label"]]
        if len(feature_cols) != RAW_FEATURE_SIZE:
            print(f"[WARN] Skipping {file}: expected {RAW_FEATURE_SIZE} features, got {len(feature_cols)}")
            continue

        source_name = Path(file).stem
        for video_id, group in df.groupby("video_id", sort=False):
            label = str(group["label"].iloc[0])
            if label in exclude_labels:
                continue
            features = group[feature_cols].to_numpy(dtype=np.float32)
            sequence_key = f"{source_name}::{video_id}"
            sequences.append(
                {
                    "sequence_key": sequence_key,
                    "video_id": str(video_id),
                    "source": source_name,
                    "label": label,
                    "features": features,
                }
            )

    if sequences:
        lengths = [len(item["features"]) for item in sequences]
        print(f"  Sequences loaded: {len(sequences)}")
        print(f"  Length min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}")
        print(f"  Labels: {dict(Counter(item['label'] for item in sequences))}")
    return sequences


def load_split_manifest(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    if "split" not in df.columns:
        raise ValueError("Split manifest must contain a 'split' column.")

    key_column = "sequence_key" if "sequence_key" in df.columns else "video_id"
    return {str(row[key_column]): str(row["split"]).lower() for _, row in df.iterrows()}


def split_data(sequences: list[dict], split_manifest: str | None, val_size: float):
    split_map = load_split_manifest(split_manifest)
    if split_map:
        train_items, val_items = [], []
        for item in sequences:
            split = split_map.get(item["sequence_key"], split_map.get(item["video_id"], "train"))
            if split == "val":
                val_items.append(item)
            elif split == "test":
                continue
            else:
                train_items.append(item)

        if not train_items or not val_items:
            print("[WARN] Split manifest did not produce non-empty train/val sets; falling back to random split.")
            return split_data(sequences, None, val_size)
        return train_items, val_items

    labels = [item["label"] for item in sequences]
    counts = Counter(labels)
    stratify = labels if min(counts.values()) >= 2 else None
    if stratify is None:
        print("[WARN] Some classes have <2 samples; using non-stratified split.")

    return train_test_split(
        sequences,
        test_size=val_size,
        random_state=42,
        stratify=stratify,
    )


class SignLanguageDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        label_encoder: LabelEncoder,
        target_frames: int,
        include_velocity: bool,
    ):
        self.items = items
        self.label_encoder = label_encoder
        self.target_frames = target_frames
        self.include_velocity = include_velocity

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        sequence = prepare_sequence(
            item["features"],
            target_frames=self.target_frames,
            include_velocity=self.include_velocity,
        )
        label = self.label_encoder.transform([item["label"]])[0]
        return torch.tensor(sequence, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def run_epoch(model, data_loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true, y_pred = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for sequences, labels in tqdm(data_loader, leave=False):
            sequences = sequences.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(sequences)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = torch.argmax(outputs, dim=1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(y_true))
    accuracy = accuracy_score(y_true, y_pred) if y_true else 0.0
    return avg_loss, accuracy, y_true, y_pred


def save_model_config(
    model_dir: Path,
    classes: np.ndarray,
    target_frames: int,
    include_velocity: bool,
    architecture: str,
    exclude_labels: list[str],
    dropout: float,
    weight_decay: float,
    training_mode: str,
) -> None:
    config = {
        "architecture": architecture,
        "target_frames": target_frames,
        "include_velocity": include_velocity,
        "raw_feature_size": RAW_FEATURE_SIZE,
        "model_file": "sign_language_cnn_lstm.pth",
        "classes_file": "classes.npy",
        "classes": classes.tolist(),
        "excluded_labels": exclude_labels,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "training_mode": training_mode,
    }
    with (model_dir / "model_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the V-Sign model v2.")
    parser.add_argument("--data-dir", default="data_extracted", help="Directory containing training CSV files.")
    parser.add_argument("--model-dir", default="models", help="Directory for model outputs.")
    parser.add_argument("--split-manifest", default=None, help="Optional CSV with video_id/sequence_key and split.")
    parser.add_argument("--epochs", type=int, default=150, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--target-frames", type=int, default=DEFAULT_TARGET_FRAMES, help="Fixed sequence length.")
    parser.add_argument("--no-velocity", action="store_true", help="Disable velocity features.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation fraction when no split manifest is used.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--dropout", type=float, default=0.55, help="Dropout for model classifier/LSTM.")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Adam weight decay.")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.")
    parser.add_argument("--train-all", action="store_true", help="Train on all sequences without validation.")
    parser.add_argument(
        "--exclude-labels",
        default=",".join(DEFAULT_EXCLUDE_LABELS),
        help="Comma-separated labels to exclude from training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    include_velocity = not args.no_velocity
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    exclude_labels = {label.strip() for label in args.exclude_labels.split(",") if label.strip()}
    if exclude_labels:
        print(f"Excluding labels: {sorted(exclude_labels)}")

    sequences = load_sequences(args.data_dir, exclude_labels=exclude_labels)
    if not sequences:
        return 1

    label_encoder = LabelEncoder()
    label_encoder.fit([item["label"] for item in sequences])
    classes = label_encoder.classes_
    print(f"Classes ({len(classes)}): {classes}")

    if args.train_all:
        train_items = sequences
        val_items = []
        print(f"Train-all mode: using all {len(train_items)} sequences for training. No validation will be run.")
    else:
        train_items, val_items = split_data(sequences, args.split_manifest, args.val_size)
        print(f"Train: {len(train_items)} | Val: {len(val_items)}")

    train_loader = DataLoader(
        SignLanguageDataset(train_items, label_encoder, args.target_frames, include_velocity),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = None
    if not args.train_all:
        val_loader = DataLoader(
            SignLanguageDataset(val_items, label_encoder, args.target_frames, include_velocity),
            batch_size=args.batch_size,
            shuffle=False,
        )

    model = SignLanguageBranchBiLSTMAttention(
        num_classes=len(classes),
        include_velocity=include_velocity,
        dropout=args.dropout,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler_mode = "min" if args.train_all else "max"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=scheduler_mode, factor=0.5, patience=5
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_train_acc = 0.0
    patience_counter = 0
    model_path = model_dir / "sign_language_cnn_lstm.pth"
    classes_path = model_dir / "classes.npy"

    mode_label = "train-all demo" if args.train_all else "standard"
    print(f"\nStarting training ({mode_label}, max {args.epochs} epochs, patience={args.patience})...")
    print("=" * 75)

    best_val_true, best_val_pred = [], []
    for epoch in range(args.epochs):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer)

        if args.train_all:
            scheduler.step(train_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch + 1:03d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"LR: {current_lr:.6f}"
            )
            improved = train_loss < best_train_loss
            if improved:
                best_train_loss = train_loss
                best_train_acc = train_acc
        else:
            val_loss, val_acc, val_true, val_pred = run_epoch(model, val_loader, criterion)
            scheduler.step(val_acc)
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch + 1:03d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f}"
            )
            improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_val_true, best_val_pred = val_true, val_pred

        if improved:
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
            np.save(classes_path, classes)
            save_model_config(
                model_dir,
                classes,
                args.target_frames,
                include_velocity,
                architecture="branch_bilstm_attention_v2",
                exclude_labels=sorted(exclude_labels),
                dropout=args.dropout,
                weight_decay=args.weight_decay,
                training_mode="train_all" if args.train_all else "standard",
            )
            if args.train_all:
                print(f"  Model improved and saved. (train_loss={train_loss:.4f}, train_acc={train_acc:.4f})")
            else:
                print(f"  Model improved and saved. (val_acc={val_acc:.4f}, val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered at epoch {epoch + 1}.")
                break

    if best_val_true and not args.train_all:
        print("\nBest validation report:")
        class_indices = np.arange(len(classes))
        print(
            classification_report(
                best_val_true,
                best_val_pred,
                labels=class_indices,
                target_names=classes,
                zero_division=0,
            )
        )
        print("Confusion matrix:")
        print(confusion_matrix(best_val_true, best_val_pred, labels=class_indices))

    print("\nTraining complete!")
    if args.train_all:
        print(f"  Best train_acc: {best_train_acc:.4f}")
        print(f"  Best train_loss: {best_train_loss:.4f}")
    else:
        print(f"  Best val_acc: {best_val_acc:.4f}")
        print(f"  Best val_loss: {best_val_loss:.4f}")
    print(f"  Model saved: {model_path}")
    print(f"  Classes saved: {classes_path}")
    print(f"  Config saved: {model_dir / 'model_config.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
