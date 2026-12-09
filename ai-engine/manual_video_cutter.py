"""
Manual video cutter for V-Sign raw videos.

Use this when one raw video contains many repeated gestures. The script lets you
mark start/end frames and saves each gesture as a separate clip:

    segmented_videos/<label>/<source_stem>_seq001.mp4

Controls:
    SPACE  play/pause
    F      toggle horizontal flip for saved segments
    1/2/3/4 playback speed: 1x/2x/4x/8x
    A/D    step backward/forward by 1 frame while paused
    J/L    jump backward/forward by 10 frames while paused
    U/O    jump backward/forward by 1 second
    B/[    mark segment start at current frame
    E/]    mark segment end at current frame
    S      save marked segment
    R      reset current marks
    N      next video
    P      previous video
    Q/ESC  quit

Example:
    python manual_video_cutter.py
    python manual_video_cutter.py --input raw_videos --output segmented_videos
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MANIFEST_COLUMNS = [
    "clip_path",
    "label",
    "source_video",
    "source_stem",
    "segment_index",
    "start_frame",
    "end_frame",
    "fps",
    "output_fps",
    "frame_count",
    "duration_seconds",
    "flipped_horizontal",
]


@dataclass
class VideoInfo:
    path: Path
    label: str
    stem: str
    fps: float
    frame_count: int
    width: int
    height: int


def parse_label(path: Path) -> str:
    """
    Parse labels from filenames like:
        ca_phe_01.mp4 -> ca_phe
        da_06.mp4     -> da
        nong.mp4      -> nong
    """
    stem = path.stem
    label = re.sub(r"[_-]?\d+$", "", stem).strip("_-")
    return label or stem


def discover_videos(input_dir: Path) -> list[Path]:
    videos = [
        path
        for path in sorted(input_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return videos


def read_video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return VideoInfo(
        path=path,
        label=parse_label(path),
        stem=path.stem,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
    )


def ensure_manifest(manifest_path: Path) -> None:
    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            existing_rows = list(reader)
            existing_columns = reader.fieldnames or []
        if all(column in existing_columns for column in MANIFEST_COLUMNS):
            return

        merged_rows = []
        for row in existing_rows:
            merged_rows.append({column: row.get(column, "") for column in MANIFEST_COLUMNS})
        with manifest_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(merged_rows)
        return
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()


def append_manifest(manifest_path: Path, row: dict) -> None:
    ensure_manifest(manifest_path)
    with manifest_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writerow(row)


def next_segment_index(output_label_dir: Path, source_stem: str) -> int:
    existing = sorted(output_label_dir.glob(f"{source_stem}_seq*.mp4"))
    max_index = 0
    pattern = re.compile(r"_seq(\d+)$")
    for path in existing:
        match = pattern.search(path.stem)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return max_index + 1


def save_segment(
    info: VideoInfo,
    start_frame: int,
    end_frame: int,
    output_dir: Path,
    manifest_path: Path,
    flip_horizontal: bool,
    max_output_width: int,
    max_output_fps: float,
) -> Path:
    if start_frame > end_frame:
        start_frame, end_frame = end_frame, start_frame

    start_frame = max(0, start_frame)
    end_frame = min(info.frame_count - 1, end_frame)
    if end_frame <= start_frame:
        raise ValueError("Segment end must be after start.")

    label_dir = output_dir / info.label
    label_dir.mkdir(parents=True, exist_ok=True)
    segment_index = next_segment_index(label_dir, info.stem)
    output_path = label_dir / f"{info.stem}_seq{segment_index:03d}.mp4"
    scale = min(1.0, max_output_width / max(1, info.width))
    output_width = int(round(info.width * scale))
    output_height = int(round(info.height * scale))
    if output_width % 2:
        output_width -= 1
    if output_height % 2:
        output_height -= 1
    output_size = (max(2, output_width), max(2, output_height))
    output_fps = min(info.fps, max_output_fps) if max_output_fps > 0 else info.fps
    frame_stride = max(1, int(round(info.fps / output_fps))) if output_fps > 0 else 1
    output_fps = info.fps / frame_stride

    cap = cv2.VideoCapture(str(info.path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {info.path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        output_fps,
        output_size,
    )

    frame_number = start_frame
    written = 0
    while frame_number <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if (frame_number - start_frame) % frame_stride == 0:
            if flip_horizontal:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != output_size[0] or frame.shape[0] != output_size[1]:
                frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
        frame_number += 1

    writer.release()
    cap.release()

    if written == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("No frames were written.")

    append_manifest(
        manifest_path,
        {
            "clip_path": str(output_path),
            "label": info.label,
            "source_video": str(info.path),
            "source_stem": info.stem,
            "segment_index": segment_index,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "fps": round(info.fps, 3),
            "output_fps": round(output_fps, 3),
            "frame_count": written,
            "duration_seconds": round(written / output_fps, 3),
            "flipped_horizontal": int(flip_horizontal),
        },
    )
    return output_path


def draw_overlay(
    frame,
    info: VideoInfo,
    video_index: int,
    video_total: int,
    current_frame: int,
    paused: bool,
    start_frame: int | None,
    end_frame: int | None,
    flip_horizontal: bool,
    playback_speed: float,
) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 122), (0, 0, 0), -1)

    status = "PAUSED" if paused else "PLAYING"
    orientation = "FLIP=ON" if flip_horizontal else "FLIP=OFF"
    speed = f"{playback_speed:g}x"
    seconds = current_frame / info.fps if info.fps else 0.0
    total_seconds = info.frame_count / info.fps if info.fps else 0.0
    marks = f"start={start_frame if start_frame is not None else '-'} end={end_frame if end_frame is not None else '-'}"

    lines = [
        f"[{video_index + 1}/{video_total}] {info.path.name} | label={info.label} | {status} | {orientation} | speed={speed}",
        f"frame={current_frame}/{info.frame_count - 1} | time={seconds:.2f}/{total_seconds:.2f}s | {marks}",
        "SPACE play/pause | 1/2/3/4 speed | F flip | B start | E end | S save | A/D step | J/L 10f | U/O 1s | N/P | Q",
    ]

    for i, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (12, 30 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def show_message(window_name: str, message: str) -> None:
    print(message)
    image = np.full((180, 900, 3), (30, 30, 30), dtype=np.uint8)
    cv2.putText(image, message[:90], (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow(window_name, image)
    cv2.waitKey(700)


def cut_video(
    info: VideoInfo,
    video_index: int,
    video_total: int,
    output_dir: Path,
    manifest_path: Path,
    max_output_width: int,
    max_output_fps: float,
) -> str:
    cap = cv2.VideoCapture(str(info.path))
    if not cap.isOpened():
        print(f"[WARN] Cannot open {info.path}")
        return "next"

    window_name = "V-Sign Manual Video Cutter"
    current_frame = 0
    paused = True
    start_frame: int | None = None
    end_frame: int | None = None
    flip_horizontal = False
    playback_speed = 2.0
    seek_needed = True
    frame = None

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        if seek_needed:
            current_frame = max(0, min(info.frame_count - 1, current_frame))
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                current_frame = max(0, info.frame_count - 1)
                paused = True
                continue
            seek_needed = False
        elif not paused:
            ret, frame = cap.read()
            if not ret:
                current_frame = max(0, info.frame_count - 1)
                paused = True
                seek_needed = True
                continue

        display_frame = cv2.flip(frame, 1) if flip_horizontal else frame.copy()
        draw_overlay(
            display_frame,
            info,
            video_index,
            video_total,
            current_frame,
            paused,
            start_frame,
            end_frame,
            flip_horizontal,
            playback_speed,
        )
        cv2.imshow(window_name, display_frame)

        delay = 0 if paused else max(1, int(1000 / max(1.0, info.fps * playback_speed)))
        key = cv2.waitKey(delay) & 0xFF

        if key in (ord("q"), 27):
            cap.release()
            cv2.destroyWindow(window_name)
            return "quit"
        if key == ord(" "):
            paused = not paused
        elif key == ord("1"):
            playback_speed = 1.0
            print(f"[SPEED] {playback_speed:g}x")
        elif key == ord("2"):
            playback_speed = 2.0
            print(f"[SPEED] {playback_speed:g}x")
        elif key == ord("3"):
            playback_speed = 4.0
            print(f"[SPEED] {playback_speed:g}x")
        elif key == ord("4"):
            playback_speed = 8.0
            print(f"[SPEED] {playback_speed:g}x")
        elif key == ord("f"):
            flip_horizontal = not flip_horizontal
            print(f"[FLIP] horizontal flip {'ON' if flip_horizontal else 'OFF'} for {info.path.name}")
        elif key in (ord("b"), ord("[")):
            start_frame = current_frame
            print(f"[MARK] start={start_frame} for {info.path.name}")
        elif key in (ord("e"), ord("]")):
            end_frame = current_frame
            print(f"[MARK] end={end_frame} for {info.path.name}")
        elif key == ord("r"):
            start_frame = None
            end_frame = None
            print(f"[RESET] marks cleared for {info.path.name}")
        elif key == ord("s"):
            if start_frame is None or end_frame is None:
                show_message(window_name, "Mark start '[' and end ']' before saving.")
            else:
                try:
                    output_path = save_segment(
                        info,
                        start_frame,
                        end_frame,
                        output_dir,
                        manifest_path,
                        flip_horizontal,
                        max_output_width,
                        max_output_fps,
                    )
                    show_message(window_name, f"Saved: {output_path.name}")
                    start_frame = None
                    end_frame = None
                except Exception as exc:
                    show_message(window_name, f"Save failed: {exc}")
        elif key == ord("n"):
            cap.release()
            cv2.destroyWindow(window_name)
            return "next"
        elif key == ord("p"):
            cap.release()
            cv2.destroyWindow(window_name)
            return "previous"
        elif paused and key == ord("a"):
            current_frame = max(0, current_frame - 1)
            seek_needed = True
        elif paused and key == ord("d"):
            current_frame = min(info.frame_count - 1, current_frame + 1)
            seek_needed = True
        elif paused and key == ord("j"):
            current_frame = max(0, current_frame - 10)
            seek_needed = True
        elif paused and key == ord("l"):
            current_frame = min(info.frame_count - 1, current_frame + 10)
            seek_needed = True
        elif key == ord("u"):
            current_frame = max(0, current_frame - int(round(info.fps)))
            paused = True
            seek_needed = True
        elif key == ord("o"):
            current_frame = min(info.frame_count - 1, current_frame + int(round(info.fps)))
            paused = True
            seek_needed = True

        if not paused:
            current_frame += 1
            if current_frame >= info.frame_count:
                current_frame = info.frame_count - 1
                paused = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manually cut V-Sign raw videos into gesture clips.")
    parser.add_argument("--input", default="raw_videos", help="Input raw video directory.")
    parser.add_argument("--output", default="segmented_videos", help="Output directory for cut clips.")
    parser.add_argument("--manifest", default="segmented_videos/manifest.csv", help="Manifest CSV path.")
    parser.add_argument("--max-output-width", type=int, default=1280, help="Downscale saved clips to this max width.")
    parser.add_argument("--max-output-fps", type=float, default=30.0, help="Limit saved clip FPS by dropping frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    manifest_path = Path(args.manifest)

    if not input_dir.exists():
        print(f"[ERROR] Input directory does not exist: {input_dir}")
        return 1

    videos = discover_videos(input_dir)
    if not videos:
        print(f"[ERROR] No videos found in {input_dir}")
        return 1

    ensure_manifest(manifest_path)
    infos = [read_video_info(path) for path in videos]
    print(f"Found {len(infos)} videos.")
    print(f"Output: {output_dir}")
    print(f"Manifest: {manifest_path}")

    index = 0
    while 0 <= index < len(infos):
        action = cut_video(
            infos[index],
            index,
            len(infos),
            output_dir,
            manifest_path,
            args.max_output_width,
            args.max_output_fps,
        )
        if action == "quit":
            break
        if action == "previous":
            index = max(0, index - 1)
        else:
            index += 1

    cv2.destroyAllWindows()
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
