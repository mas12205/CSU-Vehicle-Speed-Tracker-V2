"""
train.py
--------
CSC 126 Final Project (Deliverable #3 — Model Training & Evaluation Script)
Option 1: CSU Vehicle Speed Tracker — YOLOv8s Upgrade
Authors: Chepher John Peling, Sam Coil Ladao Docena, Joed Remedios

This script handles:
1. Dataset structure exploration & visualization (class distribution + sample boxes)
2. YOLOv8s training with domain-appropriate augmentations
3. Validation & rubric metric reporting (Precision, Recall, mAP50, mAP50-95, speed)
4. Cleanly labeled 2x2 training/validation graphs exported from results.csv

Usage:
    python train.py --data dataset/data.yaml --epochs 40 --batch 16
    python train.py --data dataset/data.yaml --explore-only
"""

import argparse
import json
from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    """Parse command-line arguments for dataset exploration and YOLOv8 training."""
    ap = argparse.ArgumentParser(description="Train and evaluate YOLOv8 vehicle detector")
    ap.add_argument("--data", default="dataset/data.yaml", help="Path to YOLOv8 data.yaml")
    ap.add_argument("--model", default="yolov8s.pt", help="YOLOv8 variant weights (e.g., yolov8s.pt)")
    ap.add_argument("--epochs", type=int, default=40, help="Number of training epochs (20-50 recommended)")
    ap.add_argument("--imgsz", type=int, default=640, help="Input image size")
    ap.add_argument("--batch", type=int, default=16, help="Batch size")
    ap.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    ap.add_argument("--device", default="", help="Device: '' for auto, '0' for GPU, 'cpu' for CPU")
    ap.add_argument("--project", default="runs/detect", help="Ultralytics output project directory")
    ap.add_argument("--name", default="csu_vehicle_yolov8s", help="Run name")
    ap.add_argument("--out-dir", default="outputs", help="Directory for custom charts and JSON metrics")
    ap.add_argument("--explore-only", action="store_true", help="Explore dataset and exit without training")
    return ap.parse_args()


def _normalize_names(raw_names):
    """Convert data.yaml names (list or dict) into a {int_id: str_name} dictionary."""
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError(f"Unsupported names format in data.yaml: {type(raw_names)}")


def _resolve_split_images_dir(data_yaml_path: Path, entry: str) -> Path:
    """Resolve Roboflow/YOLOv8 split paths (e.g. ../train/images or train/images)."""
    base = data_yaml_path.parent
    raw = Path(entry)
    candidates = [
        raw if raw.is_absolute() else (base / raw).resolve(),
        (base.parent / raw).resolve(),
    ]
    # Handle Roboflow's common "../train/images" when data.yaml sits inside dataset/
    parts = raw.parts
    if len(parts) >= 2 and parts[0] == "..":
        candidates.append((base / Path(*parts[1:])).resolve())

    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _images_to_labels_dir(images_dir: Path) -> Path:
    """Map .../images directory to its corresponding .../labels directory."""
    if images_dir.name == "images":
        return images_dir.parent / "labels"
    return images_dir.parent / "labels"


def _list_images(folder: Path):
    """Return sorted list of image paths in a folder."""
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def explore_dataset(data_yaml_path: Path, out_dir: Path):
    """
    Inspect YOLOv8 dataset structure, print split/label details, and save:
    - dataset_class_distribution.png
    - dataset_sample_annotations.png
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = _normalize_names(cfg["names"])
    print("\n=== Dataset Exploration (YOLOv8 Format) ===")
    print(f"Config file : {data_yaml_path}")
    print(f"Classes ({len(names)}): {names}")

    split_keys = [k for k in ("train", "val", "test") if k in cfg and cfg[k]]
    split_image_counts = {}
    split_class_counts = {}
    train_images = []
    train_labels_dir = None

    for split in split_keys:
        img_dir = _resolve_split_images_dir(data_yaml_path, cfg[split])
        lbl_dir = _images_to_labels_dir(img_dir)
        imgs = _list_images(img_dir)
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        split_image_counts[split] = len(imgs)

        if split == "train":
            train_images = imgs
            train_labels_dir = lbl_dir

        counts = {cid: 0 for cid in names}
        for lbl_file in lbls:
            with open(lbl_file, encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(float(parts[0]))
                        counts[cid] = counts.get(cid, 0) + 1
        split_class_counts[split] = counts
        print(f"  [{split:<5}] images={len(imgs):>5} | labels={len(lbls):>5} | dir={img_dir}")

    total_imgs = sum(split_image_counts.values())
    if total_imgs > 0:
        pcts = ", ".join(f"{k}: {100.0 * v / total_imgs:.1f}%" for k, v in split_image_counts.items())
        print(f"Split ratio : {pcts} (total={total_imgs})")

    # Show a sample YOLO label file to document normalized bounding-box format
    if train_labels_dir and train_labels_dir.exists():
        sample_lbl = next(
            (p for p in sorted(train_labels_dir.glob("*.txt")) if p.stat().st_size > 0),
            None,
        )
        if sample_lbl:
            with open(sample_lbl, encoding="utf-8") as lf:
                sample_lines = [line.strip() for line in lf.readlines()[:3] if line.strip()]
            print(f"\nSample label file ({sample_lbl.name}) [class_id x_center y_center width height]:")
            for ln in sample_lines:
                print(f"  {ln}")

    # Plot class distribution across splits
    if split_class_counts:
        df_dist = pd.DataFrame(
            {split: [split_class_counts[split].get(cid, 0) for cid in names] for split in split_keys},
            index=[names[cid] for cid in names],
        )
        ax = df_dist.plot(kind="bar", figsize=(10, 5), edgecolor="black", linewidth=0.6)
        ax.set_title("Bounding-Box Instances per Class Across Dataset Splits", fontsize=13, fontweight="bold")
        ax.set_xlabel("Vehicle Class", fontsize=11)
        ax.set_ylabel("Number of Annotated Bounding Boxes", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        dist_path = out_dir / "dataset_class_distribution.png"
        plt.savefig(dist_path, dpi=200)
        plt.close()
        print(f"Saved class distribution chart: {dist_path}")

    # Plot 2x3 sample annotated training images
    if train_images and train_labels_dir:
        rng = random.Random(42)
        chosen = rng.sample(train_images, k=min(6, len(train_images)))
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()
        palette = [
            (0, 220, 0), (255, 165, 0), (0, 180, 255),
            (255, 0, 180), (255, 255, 0), (180, 100, 255),
        ]

        for idx, ax in enumerate(axes):
            if idx >= len(chosen):
                ax.axis("off")
                continue
            img_path = chosen[idx]
            img = cv2.imread(str(img_path))
            if img is None:
                ax.axis("off")
                continue
            h, w = img.shape[:2]
            lbl_path = train_labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                with open(lbl_path, encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cid = int(float(parts[0]))
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = int((xc - bw / 2) * w)
                        y1 = int((yc - bh / 2) * h)
                        x2 = int((xc + bw / 2) * w)
                        y2 = int((yc + bh / 2) * h)
                        color = palette[cid % len(palette)]
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        label_txt = names.get(cid, str(cid))
                        cv2.putText(
                            img, label_txt, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                        )
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(img_path.name, fontsize=9)
            ax.axis("off")

        fig.suptitle("Representative Training Images with Ground-Truth YOLOv8 Annotations", fontsize=14, fontweight="bold")
        plt.tight_layout()
        samples_path = out_dir / "dataset_sample_annotations.png"
        plt.savefig(samples_path, dpi=200)
        plt.close()
        print(f"Saved sample annotations grid: {samples_path}")


def train_model(args):
    """Train YOLOv8s on the prepared dataset and return (best_weights_path, run_dir)."""
    from ultralytics import YOLO

    print("\n=== Starting YOLOv8 Training ===")
    print(
        f"Model={args.model} | Epochs={args.epochs} | ImgSz={args.imgsz} | "
        f"Batch={args.batch} | Patience={args.patience}"
    )
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "plots": True,
        # Domain-motivated augmentations for campus road & lighting robustness
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "scale": 0.5,
        "translate": 0.1,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    run_dir = Path(results.save_dir) if hasattr(results, "save_dir") else Path(args.project) / args.name
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = run_dir / "weights" / "last.pt"
    print(f"Training complete. Best weights: {best_weights}")
    return best_weights, run_dir


def evaluate_model(best_weights: Path, data_yaml_path: Path, imgsz: int, out_dir: Path):
    """Validate best.pt and export Precision, Recall, mAP50, mAP50-95, and speed metrics."""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(best_weights))
    metrics = model.val(data=str(data_yaml_path), imgsz=imgsz, plots=True)

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    speed = {k: round(float(v), 2) for k, v in metrics.speed.items()}
    inf_ms = speed.get("inference", 0.0)
    fps = round(1000.0 / inf_ms, 2) if inf_ms > 0 else 0.0

    per_class = {}
    if hasattr(metrics.box, "ap50") and hasattr(metrics, "names"):
        for idx, ap in enumerate(metrics.box.ap50):
            cls_name = metrics.names.get(idx, str(idx))
            per_class[cls_name] = round(float(ap), 4)

    summary = {
        "weights": str(best_weights),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "speed_ms_per_image": speed,
        "implied_inference_fps": fps,
        "per_class_mAP50": per_class,
    }

    print("\n=== Validation Metrics Summary ===")
    print(f"  Precision (P) : {summary['precision']:.4f}")
    print(f"  Recall (R)    : {summary['recall']:.4f}")
    print(f"  mAP@0.50      : {summary['mAP50']:.4f}")
    print(f"  mAP@0.50:0.95 : {summary['mAP50_95']:.4f}")
    print(f"  Speed (ms/img): {speed} -> ~{fps:.1f} FPS (inference only)")
    if per_class:
        print(f"  Per-class AP50: {per_class}")

    metrics_path = out_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation metrics: {metrics_path}")
    return summary


def plot_training_curves(run_dir: Path, out_dir: Path):
    """Generate a cleanly labeled 2x2 figure of training/validation losses and metrics."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        print(f"Warning: {csv_path} not found; skipping custom training curve plot.")
        return

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Training Losses
    ax = axes[0, 0]
    for col, lbl in [
        ("train/box_loss", "Box Loss"),
        ("train/cls_loss", "Class Loss"),
        ("train/dfl_loss", "DFL Loss"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], linewidth=2, label=lbl)
    ax.set_title("Training Losses vs. Epoch", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 2. Validation Losses
    ax = axes[0, 1]
    for col, lbl in [
        ("val/box_loss", "Val Box Loss"),
        ("val/cls_loss", "Val Class Loss"),
        ("val/dfl_loss", "Val DFL Loss"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], linewidth=2, label=lbl)
    ax.set_title("Validation Losses vs. Epoch", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 3. Precision & Recall
    ax = axes[1, 0]
    for col, lbl in [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], linewidth=2, label=lbl)
    ax.set_title("Validation Precision & Recall vs. Epoch", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    # 4. mAP50 & mAP50-95
    ax = axes[1, 1]
    for col, lbl in [
        ("metrics/mAP50(B)", "mAP@0.50"),
        ("metrics/mAP50-95(B)", "mAP@0.50:0.95"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], linewidth=2, label=lbl)
    ax.set_title("Validation mAP vs. Epoch", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP (0.0 - 1.0)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.suptitle("YOLOv8s Training & Validation Performance Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "training_curves_labeled.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved labeled training curves: {out_path}")


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    out_dir = Path(args.out_dir)

    if not data_yaml.exists():
        raise SystemExit(
            f"Dataset config not found: {data_yaml}\n"
            "Export your YOLOv8 dataset from Roboflow into 'dataset/' first."
        )

    explore_dataset(data_yaml, out_dir)
    if args.explore_only:
        return

    best_weights, run_dir = train_model(args)
    evaluate_model(best_weights, data_yaml, args.imgsz, out_dir)
    plot_training_curves(run_dir, out_dir)


if __name__ == "__main__":
    main()
