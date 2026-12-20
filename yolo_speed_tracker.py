"""
yolo_speed_tracker.py
---------------------
CSC 126 Final Project (Option 1: Midterm Continuation & Upgrade)
CSU Vehicle Speed Tracker v2 — YOLOv8s + Homography Speed Estimation
Authors: Chepher John Peling, Sam Coil Ladao Docena, Joed Remedios

Upgrades over the Midterm classical OpenCV baseline:
1. Replaces MOG2 grayscale background subtraction with custom-trained YOLOv8s
   to eliminate shadow/rain/headlight false blobs and separate overlapping cars.
2. Adds vehicle-type recognition (car, motorcycle, bus, truck, etc.) and ignores
   non-vehicle objects.
3. Uses bounding-box bottom-center (tire/road contact point) in the homography
   instead of box center, reducing perspective speed drift.
4. Logs speeding violations (frame, timestamp, track ID, class, speed) to CSV.
5. Supports `--detector mog2` for side-by-side midterm baseline comparison.

Usage:
    python yolo_speed_tracker.py --source test_media/videos/campus.mp4 --weights best.pt
    python yolo_speed_tracker.py --source midterm_baseline/sample_input/traffic.mp4 --calib midterm_baseline/calibration.json --detector mog2
"""

import argparse
import csv
import os
from pathlib import Path
import time

import cv2
import numpy as np

import speed_utils as su
from tracker import CentroidTracker


def parse_args():
    """Parse command-line options for the upgraded speed tracker."""
    ap = argparse.ArgumentParser(description="CSU Vehicle Speed Tracker v2 (YOLOv8 + Homography)")
    ap.add_argument("--source", default="0", help="0 for webcam, or path to video file")
    ap.add_argument("--calib", default="calibration.json", help="Calibration JSON file")
    ap.add_argument("--width-m", type=float, default=6.0, help="Real width (m) of road rectangle")
    ap.add_argument("--length-m", type=float, default=10.0, help="Real length (m) of road rectangle")
    ap.add_argument("--limit", type=float, default=30.0, help="Campus speed limit in km/h")
    ap.add_argument("--width", type=int, default=960, help="Resize frame width for processing")
    ap.add_argument("--detector", choices=["yolo", "mog2"], default="yolo", help="Detection backend")
    ap.add_argument(
        "--weights",
        default="runs/detect/csu_vehicle_yolov8s/weights/best.pt",
        help="Path to trained YOLOv8 weights (best.pt)",
    )
    ap.add_argument("--conf", type=float, default=0.35, help="YOLOv8 confidence threshold")
    ap.add_argument(
        "--exclude-classes",
        nargs="*",
        default=[],
        help="Class names to ignore when tracking vehicles (e.g., --exclude-classes person pedestrian)",
    )
    ap.add_argument("--min-area", type=int, default=1200, help="MOG2 min contour area (pixels)")
    ap.add_argument("--save-video", default=None, help="Optional output .mp4 path")
    ap.add_argument("--shots-dir", default="screenshots", help="Folder for saved screenshots")
    ap.add_argument("--violations-csv", default="outputs/violations.csv", help="CSV log for speeders")
    ap.add_argument("--headless", action="store_true", help="Run without GUI windows")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = no limit)")
    ap.add_argument("--auto-shots", type=int, default=0, help="Save screenshot every N frames in headless mode")
    return ap.parse_args()


def detect_vehicles_yolo(frame, model, conf_thresh, roi_poly, exclude_classes=None):
    """Run YOLOv8 inference and keep non-excluded detections whose road-contact point is inside ROI."""
    results = model.predict(source=frame, conf=conf_thresh, verbose=False)
    res = results[0]
    detections = []
    if res.boxes is None or len(res.boxes) == 0:
        return detections

    excluded = {c.lower() for c in (exclude_classes or ())}
    names = res.names
    for box in res.boxes:
        cid = int(box.cls[0])
        cls_name = str(names.get(cid, cid))
        if cls_name.lower() in excluded:
            continue
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cx = (x1 + x2) // 2
        bottom_y = y2  # Road-plane contact point reduces perspective height drift
        if cv2.pointPolygonTest(roi_poly, (float(cx), float(bottom_y)), False) < 0:
            continue
        conf = float(box.conf[0])
        detections.append(((cx, bottom_y), (x1, y1, max(1, x2 - x1), max(1, y2 - y1)), cls_name, conf))
    return detections


def detect_vehicles_mog2(frame, subtractor, kernel, min_area, roi_poly):
    """Classical OpenCV MOG2 baseline detector (for Option 1 comparison)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    fg = subtractor.apply(blurred)
    _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, bottom_y = x + w // 2, y + h
        if cv2.pointPolygonTest(roi_poly, (float(cx), float(bottom_y)), False) < 0:
            continue
        detections.append(((cx, bottom_y), (x, y, w, h)))
    return detections, mask


def draw_overlay(frame, tracks, roi_poly, stats, limit, detector_name, mask=None):
    """Render ROI polygon, bounding boxes, class/confidence/speed labels, and HUD."""
    out = frame.copy()
    cv2.polylines(out, [roi_poly], True, (255, 200, 0), 2)

    for tr in tracks.values():
        if tr.missing > 0:
            continue
        x, y, w, h = tr.bbox
        speeding = tr.speed_kmh is not None and tr.speed_kmh > limit
        color = (0, 0, 255) if speeding else (0, 220, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.circle(out, tr.centroid, 4, color, -1)

        if detector_name == "yolo":
            label = f"ID {tr.id} | {tr.class_name} {tr.confidence:.2f}"
        else:
            label = f"ID {tr.id}"
        if tr.speed_kmh is not None:
            label += f" | {tr.speed_kmh:4.1f} km/h"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        top_y = max(th + 10, y)
        cv2.rectangle(out, (x, top_y - th - 8), (x + tw + 6, top_y), color, -1)
        cv2.putText(out, label, (x + 3, top_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    if mask is not None:
        ih, iw = 120, 160
        inset = cv2.cvtColor(cv2.resize(mask, (iw, ih)), cv2.COLOR_GRAY2BGR)
        out[10:10 + ih, out.shape[1] - iw - 10: out.shape[1] - 10] = inset
        cv2.rectangle(out, (out.shape[1] - iw - 10, 10), (out.shape[1] - 10, 10 + ih), (255, 255, 255), 1)

    panel = [
        f"CSU Speed Tracker v2 ({detector_name.upper()})",
        f"FPS: {stats['fps']:.1f}",
        f"Vehicles counted: {stats['count']}",
        f"Speeding (> {limit:.0f} km/h): {stats['speeding']}",
        f"Top speed: {stats['top']:.1f} km/h",
    ]
    if stats["by_class"]:
        cls_summary = ", ".join(f"{k}:{v}" for k, v in sorted(stats["by_class"].items()))
        panel.append(f"Classes: {cls_summary}")

    cv2.rectangle(out, (5, 5), (360, 14 + 22 * len(panel)), (0, 0, 0), -1)
    for i, line in enumerate(panel):
        cv2.putText(out, line, (12, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return out


def main():
    args = parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    is_live = isinstance(src, int)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps != video_fps or video_fps < 1:
        video_fps = 30.0

    ok, first = cap.read()
    if not ok:
        raise SystemExit("Could not read the first frame.")
    scale = args.width / first.shape[1]
    first = cv2.resize(first, (args.width, int(first.shape[0] * scale)))

    if os.path.exists(args.calib):
        pts, wm, lm = su.load_calibration(args.calib)
        print(f"Loaded calibration from {args.calib} ({wm} m x {lm} m)")
    else:
        if args.headless:
            raise SystemExit("Headless mode requires an existing --calib file.")
        pts = su.calibrate_interactively(first)
        wm, lm = args.width_m, args.length_m
        su.save_calibration(args.calib, pts, wm, lm)
        print(f"Saved calibration to {args.calib}")

    H = su.build_homography(pts, wm, lm)
    roi_poly = np.array(pts, np.int32)

    yolo_model = None
    subtractor = None
    kernel = None
    if args.detector == "yolo":
        from ultralytics import YOLO

        if not os.path.exists(args.weights):
            raise SystemExit(f"YOLOv8 weights not found: {args.weights}")
        yolo_model = YOLO(args.weights)
        print(f"Loaded YOLOv8 weights: {args.weights}")
    else:
        subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    tracker = CentroidTracker(max_distance=90, max_missing=8)
    os.makedirs(args.shots_dir, exist_ok=True)
    Path(args.violations_csv).parent.mkdir(parents=True, exist_ok=True)

    writer = None
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            args.save_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            video_fps,
            (first.shape[1], first.shape[0]),
        )

    stats = {"fps": 0.0, "count": 0, "speeding": 0, "top": 0.0, "by_class": {}}
    speeders = set()
    violations = []
    speed_log = {}
    frame_idx = 0
    paused = False
    t_prev = time.time()
    pending = first
    out = first.copy()

    while True:
        t_loop_start = time.time()

        if not paused:
            if pending is not None:
                frame, pending = pending, None
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (args.width, int(frame.shape[0] * scale)))
            frame_idx += 1

            now = time.time()
            ts = now if is_live else frame_idx / video_fps

            mask = None
            if args.detector == "yolo":
                detections = detect_vehicles_yolo(
                    frame, yolo_model, args.conf, roi_poly, exclude_classes=args.exclude_classes
                )
            else:
                detections, mask = detect_vehicles_mog2(frame, subtractor, kernel, args.min_area, roi_poly)

            tracks = tracker.update(detections, frame_idx)
            for tr in tracks.values():
                if tr.missing > 0:
                    continue
                wx, wy = su.to_world(H, tr.centroid)
                tr.world_history.append((ts, wx, wy))
                v = su.estimate_speed_kmh(tr.world_history)
                if v is not None:
                    tr.speeds_kmh.append(v)
                    tr.speed_kmh = float(np.median(tr.speeds_kmh))
                    tr.max_speed_kmh = max(tr.max_speed_kmh, tr.speed_kmh)
                    speed_log.setdefault(tr.id, []).append(tr.speed_kmh)
                    stats["top"] = max(stats["top"], tr.speed_kmh)
                    if tr.speed_kmh > args.limit:
                        speeders.add(tr.id)
                        if not tr.violation_logged:
                            tr.violation_logged = True
                            violations.append({
                                "frame": frame_idx,
                                "timestamp_s": round(ts, 2),
                                "track_id": tr.id,
                                "class_name": tr.class_name,
                                "confidence": round(tr.confidence, 3),
                                "speed_kmh": round(tr.speed_kmh, 1),
                                "limit_kmh": args.limit,
                            })
                if tr.age >= 8 and not tr.counted:
                    tr.counted = True
                    stats["count"] += 1
                    stats["by_class"][tr.class_name] = stats["by_class"].get(tr.class_name, 0) + 1

            stats["speeding"] = len(speeders)
            stats["fps"] = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now

            out = draw_overlay(frame, tracks, roi_poly, stats, args.limit, args.detector, mask=mask)
            if writer:
                writer.write(out)
            if args.headless and args.auto_shots and frame_idx % args.auto_shots == 0:
                cv2.imwrite(os.path.join(args.shots_dir, f"frame_{frame_idx:04d}.png"), out)
            if args.max_frames and frame_idx >= args.max_frames:
                break

        if not args.headless:
            cv2.imshow("CSU Vehicle Speed Tracker v2", out)
            delay = 1 if is_live else max(1, int(1000 / video_fps - (time.time() - t_loop_start) * 1000))
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("p"), ord("P")):
                paused = not paused
            elif key in (ord("s"), ord("S")):
                shot_path = os.path.join(args.shots_dir, f"shot_{frame_idx:04d}.png")
                cv2.imwrite(shot_path, out)
                print(f"Saved screenshot: {shot_path}")
            elif key in (ord("c"), ord("C")):
                pts = su.calibrate_interactively(out)
                su.save_calibration(args.calib, pts, wm, lm)
                H = su.build_homography(pts, wm, lm)
                roi_poly = np.array(pts, np.int32)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    with open(args.violations_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame", "timestamp_s", "track_id", "class_name", "confidence", "speed_kmh", "limit_kmh"]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(violations)

    print(
        f"Done ({args.detector.upper()}). Frames: {frame_idx}, counted: {stats['count']}, "
        f"speeding: {stats['speeding']}, top speed: {stats['top']:.1f} km/h"
    )
    print(f"Violations logged to: {args.violations_csv} ({len(violations)} event(s))")


if __name__ == "__main__":
    main()
