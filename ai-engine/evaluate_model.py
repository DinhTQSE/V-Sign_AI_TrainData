"""
Evaluate a trained V-Sign model on CSV sequences.

Example:
    python evaluate_model.py --data-dir data_extracted --model-dir models
    python evaluate_model.py --data-dir data_augmented --model-dir models --split-manifest splits.csv --split test
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model_v2 import DEFAULT_TARGET_FRAMES, RAW_FEATURE_SIZE, SignLanguageBranchBiLSTMAttention, prepare_sequence


def list_training_csvs(data_dir: str) -> list[str]:
    return [
        file
        for file in sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if not os.path.basename(file).endswith("_manifest.csv")
        and os.path.basename(file) != "manifest.csv"
    ]


def load_sequences(data_dir: str) -> list[dict]:
    sequences: list[dict] = []
    for file in list_training_csvs(data_dir):
        df = pd.read_csv(file)
        if df.empty or "video_id" not in df.columns or "label" not in df.columns:
            continue

        feature_cols = [c for c in df.columns if c not in ["video_id", "label"]]
        if len(feature_cols) != RAW_FEATURE_SIZE:
            print(f"[WARN] Skipping {file}: expected {RAW_FEATURE_SIZE} features, got {len(feature_cols)}")
            continue

        source_name = Path(file).stem
        for video_id, group in df.groupby("video_id", sort=False):
            sequences.append(
                {
                    "sequence_key": f"{source_name}::{video_id}",
                    "video_id": str(video_id),
                    "label": str(group["label"].iloc[0]),
                    "features": group[feature_cols].to_numpy(dtype=np.float32),
                }
            )
    return sequences


def filter_by_split(sequences: list[dict], split_manifest: str | None, split: str) -> list[dict]:
    if not split_manifest:
        return sequences

    df = pd.read_csv(split_manifest)
    if "split" not in df.columns:
        raise ValueError("Split manifest must contain a split column.")

    key_column = "sequence_key" if "sequence_key" in df.columns else "video_id"
    split_map = {str(row[key_column]): str(row["split"]).lower() for _, row in df.iterrows()}
    wanted = split.lower()
    return [
        item
        for item in sequences
        if split_map.get(item["sequence_key"], split_map.get(item["video_id"], "")) == wanted
    ]


def load_model(model_dir: Path, device):
    classes = np.load(model_dir / "classes.npy", allow_pickle=True)
    config_path = model_dir / "model_config.json"
    config = {
        "architecture": "branch_bilstm_attention_v2",
        "target_frames": DEFAULT_TARGET_FRAMES,
        "include_velocity": True,
    }
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as file:
            config.update(json.load(file))

    model = SignLanguageBranchBiLSTMAttention(
        num_classes=len(classes),
        include_velocity=bool(config.get("include_velocity", True)),
    ).to(device)
    model.load_state_dict(torch.load(model_dir / "sign_language_cnn_lstm.pth", map_location=device))
    model.eval()
    return model, classes, config


def evaluate(sequences: list[dict], model, classes, config, device) -> tuple[list[dict], float]:
    class_to_index = {str(label): index for index, label in enumerate(classes)}
    results = []
    latencies = []

    for item in sequences:
        if item["label"] not in class_to_index:
            print(f"[WARN] Skipping label not in model classes: {item['label']}")
            continue

        prepared = prepare_sequence(
            item["features"],
            target_frames=int(config.get("target_frames", DEFAULT_TARGET_FRAMES)),
            include_velocity=bool(config.get("include_velocity", True)),
        )
        input_tensor = torch.tensor(prepared, dtype=torch.float32).unsqueeze(0).to(device)

        started = time.perf_counter()
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1).squeeze(0)
        latencies.append((time.perf_counter() - started) * 1000)

        predicted_idx = int(torch.argmax(probabilities).item())
        true_idx = class_to_index[item["label"]]
        top3_values, top3_indices = torch.topk(probabilities, min(3, len(classes)))
        top3_labels = [str(classes[index.item()]) for index in top3_indices]

        results.append(
            {
                "sequence_key": item["sequence_key"],
                "video_id": item["video_id"],
                "true_label": item["label"],
                "pred_label": str(classes[predicted_idx]),
                "confidence": round(float(probabilities[predicted_idx].item()), 4),
                "correct": predicted_idx == true_idx,
                "top3_correct": item["label"] in top3_labels,
                "top3": "|".join(top3_labels),
            }
        )

    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    return results, avg_latency


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate V-Sign model.")
    parser.add_argument("--data-dir", default="data_extracted", help="CSV data directory.")
    parser.add_argument("--model-dir", default="models", help="Model directory.")
    parser.add_argument("--split-manifest", default=None, help="Optional split manifest.")
    parser.add_argument("--split", default="test", help="Split to evaluate when using split manifest.")
    parser.add_argument("--output-dir", default="reports", help="Directory for evaluation reports.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)

    sequences = load_sequences(args.data_dir)
    sequences = filter_by_split(sequences, args.split_manifest, args.split)
    if not sequences:
        print("[ERROR] No sequences to evaluate.")
        return 1

    model, classes, config = load_model(model_dir, device)
    results, avg_latency = evaluate(sequences, model, classes, config, device)
    if not results:
        print("[ERROR] No valid results.")
        return 1

    y_true = [str(row["true_label"]) for row in results]
    y_pred = [str(row["pred_label"]) for row in results]
    labels = [str(label) for label in classes]

    accuracy = accuracy_score(y_true, y_pred)
    top3_accuracy = float(np.mean([row["top3_correct"] for row in results]))

    print(f"Sequences evaluated: {len(results)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Top-3 accuracy: {top3_accuracy:.4f}")
    print(f"Avg model latency: {avg_latency:.1f} ms/sequence")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=labels, target_names=labels, zero_division=0))
    print("Confusion matrix:")
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    print(matrix)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    results_path = output_dir / f"evaluation_{timestamp}.csv"
    matrix_path = output_dir / f"confusion_matrix_{timestamp}.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(matrix_path)
    print(f"Saved results: {results_path}")
    print(f"Saved confusion matrix: {matrix_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
