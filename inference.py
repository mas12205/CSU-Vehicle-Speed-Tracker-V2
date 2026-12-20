"""
inference.py
------------
CSC 126 Final Project (Deliverable #3 — Model Inference & Testing Script)
Option 1: CSU Vehicle Speed Tracker — YOLOv8s Upgrade
Authors: Chepher John Peling, Sam Coil Ladao Docena, Joed Remedios

Tests the final trained YOLOv8 weights (best.pt) on unseen student-captured
images or videos (Instruction #7), saves annotated predictions, logs per-box
confidence scores to CSV, and summarizes low-confidence / missed detections
to support error and limitation analysis.

Usage:
    python inference.py --weights runs/detect/csu_vehicle_yolov8s/weights/best.pt --source test_media/images
    python inference.py --weights best.pt --source test_media/videos/campus_road.mp4
"""

import argparse
import csv
from pathlib import Path
import statistics

import cv2
import matplotlib.pyplot as plt

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args():
    """Parse CLI arguments for YOLOv8 inference on unseen images or videos."""
    ap = argparse.ArgumentParser(description="Run YOLOv8 inference on unseen test images or videos")
    ap.add_argument(
        "--weights",
        default="runs/detect/csu_vehicle_yolov8s/weights/best.pt",
        help="Path to trained YOLOv8 weights (best.pt)",
    )
    ap.add_argument(
        "--source",
        required=True,
        help="Path to a single image, folder of images, or video file",
    )
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--out-dir", default="outputs/inference", help="Directory for annotated outputs & logs")
    ap.add_argument(
        "--low-conf-threshold",
        type=float,
        default=0.50,
        help="Flag detections below this confidence for error/limitation review",
    )
    return ap.parse_args()


def _collect_inputs(source_path: Path):
    """Return ('video', [path]) or ('images', [paths]) from a file or directory."""
    if source_path.is_file():
        ext = source_path.suffix.lower()
        if ext in VIDEO_EXTS:
            return "video", [source_path]
        if ext in IMAGE_EXTS:
            return "images", [source_path]
        raise SystemExit(f"Unsupported file format: {source_path}")

    if source_path.is_dir():
        imgs = sorted(p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            raise SystemExit(f"No images found in directory: {source_path}")
        return "images", imgs

    raise SystemExit(f"Source path not found: {source_path}")


def _extract_detections(result, source_name: str, frame_idx: int):
    """Extract structured detection records from one Ultralytics Result object."""
    inf_ms = float(result.speed.get("inference", 0.0)) if hasattr(result, "speed") else 0.0
    records = []
    if result.boxes is None or len(result.boxes) == 0:
        return records, inf_ms

    names = result.names
    for box in result.boxes:
        cid = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        records.append({
            "source_file": source_name,
            "frame_idx": frame_idx,
            "class_id": cid,
            "class_name": str(names.get(cid, cid)),
            "confidence": round(conf, 4),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "inference_ms": round(inf_ms, 2),
        })
    return records, inf_ms


def _build_image_grid(annotated_items, out_path: Path):
    """Save a summary grid of up to 9 annotated test images."""
    items = annotated_items[:9]
    if not items:
        return
    cols = min(3, len(items))
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1 or cols == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()

    for idx, ax in enumerate(axes):
        if idx >= len(items):
            ax.axis("off")
            continue
        name, det_count, img_bgr = items[idx]
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name} ({det_count} dets)", fontsize=10)
        ax.axis("off")

    fig.suptitle("YOLOv8s Predictions on Unseen Student-Captured Test Images", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved inference summary grid: {out_path}")


def _write_csv(records, csv_path: Path):
    """Write all detection records to CSV."""
    fieldnames = [
        "source_file", "frame_idx", "class_id", "class_name",
        "confidence", "x1", "y1", "x2", "y2", "inference_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _print_summary(mode, item_count, records, inf_times, zero_det_items, low_conf_thresh):
    """Print an Instruction #7 summary of predictions, confidence scores, and edge cases."""
    print("\n=== Unseen Data Inference Summary ===")
    print(f"  Mode              : {mode} ({item_count} {'frames' if mode == 'video' else 'images'})")
    print(f"  Total detections  : {len(records)}")

    if inf_times:
        avg_ms = statistics.mean(inf_times)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        print(f"  Avg inference     : {avg_ms:.2f} ms/frame (~{fps:.1f} FPS)")

    if records:
        confs = [r["confidence"] for r in records]
        print(
            f"  Confidence scores : min={min(confs):.3f} | "
            f"mean={statistics.mean(confs):.3f} | max={max(confs):.3f}"
        )
        per_class = {}
        for r in records:
            per_class[r["class_name"]] = per_class.get(r["class_name"], 0) + 1
        print(f"  Per-class counts  : {per_class}")

        low_conf = [r for r in records if r["confidence"] < low_conf_thresh]
        print(f"  Low-conf (<{low_conf_thresh:.2f}) : {len(low_conf)} detection(s)")
        for r in low_conf[:10]:
            print(
                f"    - {r['source_file']} (frame {r['frame_idx']}): "
                f"{r['class_name']} conf={r['confidence']:.3f}"
            )
    else:
        print("  Confidence scores : N/A (0 detections)")

    if zero_det_items:
        print(f"  Zero-detection    : {len(zero_det_items)} item(s) -> {zero_det_items[:10]}")


def run_inference(args):
    """Run YOLOv8 inference on unseen images or video and save annotated results."""
    from ultralytics import YOLO

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise SystemExit(f"Trained weights not found: {weights_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode, inputs = _collect_inputs(Path(args.source))
    model = YOLO(str(weights_path))

    all_records = []
    inf_times = []
    zero_det_items = []

    if mode == "images":
        annotated_dir = out_dir / "annotated_images"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        grid_items = []

        for idx, img_path in enumerate(inputs, start=1):
            results = model.predict(
                source=str(img_path),
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
            )
            res = results[0]
            recs, inf_ms = _extract_detections(res, img_path.name, idx)
            all_records.extend(recs)
            inf_times.append(inf_ms)
            if not recs:
                zero_det_items.append(img_path.name)

            plotted = res.plot()
            cv2.imwrite(str(annotated_dir / img_path.name), plotted)
            grid_items.append((img_path.name, len(recs), plotted))

        _build_image_grid(grid_items, out_dir / "inference_summary_grid.png")
        item_count = len(inputs)
    else:
        video_path = inputs[0]
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_video = out_dir / f"annotated_{video_path.stem}.mp4"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            results = model.predict(
                source=frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
            )
            res = results[0]
            recs, inf_ms = _extract_detections(res, video_path.name, frame_idx)
            all_records.extend(recs)
            inf_times.append(inf_ms)
            if not recs:
                zero_det_items.append(f"frame_{frame_idx}")
            writer.write(res.plot())

        cap.release()
        writer.release()
        print(f"Saved annotated video: {out_video}")
        item_count = frame_idx

    csv_path = out_dir / "detections_log.csv"
    _write_csv(all_records, csv_path)
    print(f"Saved detections log : {csv_path}")
    _print_summary(mode, item_count, all_records, inf_times, zero_det_items, args.low_conf_threshold)


if __name__ == "__main__":
    run_inference(parse_args())
