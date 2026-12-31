"""Vehicle detection and per-frame counts, with a reproducible synthetic demo."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Iterable

VEHICLES = ("car", "truck", "bus", "motorbike")
ALIASES = {"motorcycle": "motorbike"}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 pixels


def iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.box
    bx1, by1, bx2, by2 = b.box
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def filter_detections(candidates: Iterable[Detection], confidence: float, nms: float) -> list[Detection]:
    eligible = []
    for d in candidates:
        label = ALIASES.get(d.label, d.label)
        x1, y1, x2, y2 = d.box
        if (
            label in VEHICLES and math.isfinite(d.confidence)
            and confidence <= d.confidence <= 1 and all(math.isfinite(v) for v in d.box)
            and x2 > x1 and y2 > y1
        ):
            eligible.append(Detection(label, d.confidence, d.box))
    kept: list[Detection] = []
    for candidate in sorted(eligible, key=lambda d: -d.confidence):
        if not any(candidate.label == other.label and iou(candidate, other) > nms for other in kept):
            kept.append(candidate)
    return kept


def counts(detections: Iterable[Detection]) -> dict[str, int]:
    result = dict.fromkeys(VEHICLES, 0)
    for detection in detections:
        result[detection.label] += 1
    return result


def decode_yolo(rows: Iterable, labels: list[str], width: int, height: int) -> list[Detection]:
    """Convert the OpenCV Darknet Region output into pixel-space detections.

    OpenCV DNN's Region layer outputs class scores already scaled by objectness.
    Do not multiply them by row[4] again.
    """
    detections = []
    for row in rows:
        if len(row) != 5 + len(labels):
            raise ValueError("Model output does not match the COCO class labels.")
        cid = max(range(len(labels)), key=lambda i: float(row[5 + i]))
        if labels[cid] not in VEHICLES and labels[cid] not in ALIASES:
            continue
        cx, cy, w, h = (float(v) for v in row[:4])
        if not all(math.isfinite(v) for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            continue
        x1 = max(0, min(width, (cx - w / 2) * width))
        y1 = max(0, min(height, (cy - h / 2) * height))
        x2 = max(0, min(width, (cx + w / 2) * width))
        y2 = max(0, min(height, (cy + h / 2) * height))
        detections.append(Detection(labels[cid], float(row[5 + cid]), (x1, y1, x2, y2)))
    return detections


def synthetic_frames():
    path = Path(__file__).resolve().parent / "synthetic_detections.json"
    data = json.loads(path.read_text())
    for frame in data["frames"]:
        yield frame["time_seconds"], [
            Detection(x["label"], x["confidence"], tuple(x["box"])) for x in frame["candidates"]
        ]


def validate_models(cfg: Path, weights: Path, names: Path) -> list[str]:
    for file in (cfg, weights, names):
        if not file.is_file():
            raise ValueError(f"Missing model file: {file}. See README for download URLs.")
    if not cfg.read_text().lstrip().startswith("[net]"):
        raise ValueError("Expected an original Darknet YOLOv3 .cfg file.")
    if weights.stat().st_size != 248007048:
        raise ValueError("YOLOv3 weights do not have the expected size (248,007,048 bytes). "
                         "Use the original full YOLOv3 checkpoint, not Tiny or an HTML page.")
    labels = names.read_text().splitlines()
    if len(labels) != 80 or not set(VEHICLES).issubset(labels):
        raise ValueError("Expected the original 80 Darknet COCO categories in coco.names.")
    return labels


def video_frames(source: Path, cfg: Path, weights: Path, names: Path, stride: int, size: int):
    if not source.is_file():
        raise ValueError("Source must be a local video file.")
    labels = validate_models(cfg, weights, names)
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Real video inference requires: pip install -r requirements.txt") from exc
    net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
    output_layers = net.getUnconnectedOutLayersNames()
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {source.name}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input video does not specify a valid frame rate.")
        idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            h, w = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(frame, 1.0 / 255, (size, size), swapRB=True, crop=False)
            net.setInput(blob)
            layers = net.forward(output_layers)
            yield idx / fps, decode_yolo((row for layer in layers for row in layer), labels, w, h)
        if idx < 0:
            raise ValueError("Video contains no readable frames.")
    finally:
        cap.release()


def run(frames, out: Path, confidence: float, nms: float, mode: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    # Do not leave partial reports appearing successful after inference errors.
    temp = out / "counts.csv.tmp"
    totals = dict.fromkeys(VEHICLES, 0)
    frame_count = 0
    try:
        with temp.open("w", newline="") as stream:
            fields = ["frame", "time_seconds", *VEHICLES, "total"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for time, candidates in frames:
                c = counts(filter_detections(candidates, confidence, nms))
                writer.writerow({"frame": frame_count, "time_seconds": f"{time:.3f}", **c, "total": sum(c.values())})
                frame_count += 1
                for label in VEHICLES:
                    totals[label] += c[label]
        temp.replace(out / "counts.csv")
    finally:
        temp.unlink(missing_ok=True)
    summary = {
        "mode": mode,
        "frames_processed": frame_count,
        "vehicle_frame_observations": totals,
        "total_vehicle_frame_observations": sum(totals.values()),
        "confidence_threshold": confidence,
        "classwise_nms_iou_threshold": nms,
        "note": "Repeated appearances across frames are counted again; these are not unique vehicle trajectories.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run the deterministic synthetic detections (no ML weights needed).")
    source.add_argument("--source", type=Path, help="Local video file for real YOLOv3 inference.")
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--confidence", type=float, default=0.5)
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--cfg", type=Path, default=Path("models/yolov3.cfg"))
    p.add_argument("--weights", type=Path, default=Path("models/yolov3.weights"))
    p.add_argument("--names", type=Path, default=Path("models/coco.names"))
    p.add_argument("--stride", type=int, default=1, help="Process every Nth input frame in real video mode.")
    p.add_argument("--size", type=int, default=416, help="Network square input size in multiples of 32.")
    args = p.parse_args()
    if not (0 <= args.confidence <= 1 and 0 <= args.nms <= 1 and args.stride > 0 and args.size > 0 and args.size % 32 == 0):
        p.error("thresholds must be in [0,1], stride positive, and size a positive multiple of 32")
    try:
        frames = synthetic_frames() if args.demo else video_frames(args.source, args.cfg, args.weights, args.names, args.stride, args.size)
        summary = run(frames, args.output, args.confidence, args.nms, "synthetic_fixture" if args.demo else "yolov3_video")
    except Exception as exc:
        p.exit(1, f"Error: {exc}\n")
    print(json.dumps(summary, indent=2))
    print(f"Reports written to {args.output}")


if __name__ == "__main__":
    main()
