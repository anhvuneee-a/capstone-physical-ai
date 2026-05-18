"""
compile_dataset.py
──────────────────
Assemble synthetic variant images and their annotations into a YOLOv8-
compatible dataset with the canonical directory layout:

    <output_dir>/
    ├── dataset.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/

Supported input annotation formats
───────────────────────────────────
  yolo   YOLO .txt files (already normalised)   ← default
  mask   Binary PNG masks (one object class per file)
  coco   COCO JSON (instances_*.json)

YOLO label line format:  <class_id> <cx> <cy> <w> <h>
  where cx/cy/w/h are normalised to [0, 1] relative to image size.

Usage:
    # From pre-existing YOLO labels
    python compile_dataset.py \\
        --input_data_dir  data/synthetic_variants \\
        --output_yolo_dir data/yolo_dataset \\
        --label_format    yolo \\
        --class_names     "target_object"

    # From binary segmentation masks (one PNG mask per image)
    python compile_dataset.py \\
        --input_data_dir  data/synthetic_variants \\
        --output_yolo_dir data/yolo_dataset \\
        --label_format    mask \\
        --mask_suffix     _mask

    # From a COCO JSON annotation file
    python compile_dataset.py \\
        --input_data_dir  data/synthetic_variants \\
        --output_yolo_dir data/yolo_dataset \\
        --label_format    coco \\
        --coco_json       instances_train2024.json \\
        --class_names     "cup,bottle,robot_arm"
"""

import argparse
import json
import logging
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

_IMG_EXTS = {".png", ".jpg", ".jpeg"}


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compile synthetic images into a YOLOv8 dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input_data_dir",  required=True,
                   help="Root directory of the raw synthetic dataset.")
    p.add_argument("--output_yolo_dir", required=True,
                   help="Destination directory for the YOLO dataset.")
    p.add_argument("--label_format", default="yolo",
                   choices=["yolo", "mask", "coco"],
                   help="Annotation format of the input data.")
    # TODO: Replace with your actual class names (comma-separated).
    p.add_argument("--class_names", default="target_object",
                   help="Comma-separated class names, e.g. 'cup,bottle,arm'.")
    p.add_argument("--split_ratio", type=float, default=0.8,
                   help="Fraction of images reserved for training.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducible train/val splitting.")

    # Mask-specific options
    p.add_argument("--mask_suffix", default="_mask",
                   help="Suffix (before extension) that identifies mask files, "
                        "e.g. 'frame001_mask.png' for source 'frame001.png'.")
    p.add_argument("--mask_class_id", type=int, default=0,
                   help="YOLO class ID assigned to objects found in binary masks.")
    p.add_argument("--min_area_px", type=int, default=100,
                   help="Discard bounding boxes smaller than this area (px²).")

    # COCO-specific options
    p.add_argument("--coco_json", default="annotations.json",
                   help="COCO JSON filename relative to --input_data_dir.")
    return p


# ── Label conversion helpers ───────────────────────────────────────────────

def _bbox_line(class_id: int, cx: float, cy: float, bw: float, bh: float) -> str:
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def mask_to_yolo(mask_path: Path, class_id: int, min_area: int) -> list[str]:
    """
    Convert a binary PNG mask to YOLO bounding-box annotation lines.
    Uses scipy.ndimage connected-component labelling when available;
    otherwise treats the entire non-zero region as one bounding box.
    """
    mask_arr = np.array(Image.open(mask_path).convert("L")) > 127
    if not mask_arr.any():
        return []

    h, w = mask_arr.shape
    lines: list[str] = []

    try:
        from scipy import ndimage
        labeled, n_objs = ndimage.label(mask_arr)
        regions = range(1, n_objs + 1)
    except ImportError:
        labeled = mask_arr.astype(np.int32)
        regions = [1]

    for obj_id in regions:
        obj = labeled == obj_id
        ys, xs = np.where(obj)
        if ys.size == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        if (y1 - y0) * (x1 - x0) < min_area:
            continue
        cx = (x0 + x1) / 2 / w
        cy = (y0 + y1) / 2 / h
        bw = (x1 - x0) / w
        bh = (y1 - y0) / h
        lines.append(_bbox_line(class_id, cx, cy, bw, bh))

    return lines


def coco_to_yolo(json_path: Path) -> dict[str, list[str]]:
    """Parse a COCO instances JSON and return {filename: [yolo_line, ...]}."""
    with open(json_path) as fh:
        coco = json.load(fh)

    id2img = {img["id"]: img for img in coco["images"]}
    result: dict[str, list[str]] = {img["file_name"]: [] for img in coco["images"]}

    for ann in coco["annotations"]:
        img = id2img[ann["image_id"]]
        iw, ih = img["width"], img["height"]
        x, y, bw, bh = ann["bbox"]          # COCO: x_min, y_min, w, h (pixels)
        cx = (x + bw / 2) / iw
        cy = (y + bh / 2) / ih
        nw, nh = bw / iw, bh / ih
        cls = ann["category_id"] - 1         # COCO 1-indexed → YOLO 0-indexed
        result[img["file_name"]].append(_bbox_line(cls, cx, cy, nw, nh))

    return result


# ── Dataset structure helpers ──────────────────────────────────────────────

def make_dirs(output_dir: Path) -> None:
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_yaml(output_dir: Path, class_names: list[str]) -> None:
    content = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "\n"
        f"nc: {len(class_names)}\n"
        f"names: {class_names}\n"
    )
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(content)
    log.info(f"Wrote dataset config: {yaml_path}")


def copy_sample(img_path: Path, label_lines: list[str],
                output_dir: Path, split: str) -> None:
    shutil.copy2(img_path, output_dir / "images" / split / img_path.name)
    lbl = output_dir / "labels" / split / f"{img_path.stem}.txt"
    lbl.write_text("\n".join(label_lines))


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()
    input_dir   = Path(args.input_data_dir)
    output_dir  = Path(args.output_yolo_dir)
    class_names = [n.strip() for n in args.class_names.split(",")]

    make_dirs(output_dir)

    samples: list[tuple[Path, list[str]]] = []

    # ── Collect (image, labels) pairs ─────────────────────────────────────
    if args.label_format == "yolo":
        # Supports two layouts:
        #   A) flat root: input_dir/*.{jpg,png}  +  input_dir/labels/*.txt
        #   B) sub-dirs:  input_dir/images/*.{jpg,png}  +  input_dir/labels/*.txt
        img_dir = input_dir / "images" if (input_dir / "images").is_dir() else input_dir
        lbl_dir = input_dir / "labels"
        if not lbl_dir.is_dir():
            log.error(f"Labels directory not found: {lbl_dir}")
            sys.exit(1)

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in _IMG_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                log.warning(f"No label for {img_path.name} – skipped.")
                continue
            lines = [l for l in lbl_path.read_text().splitlines() if l.strip()]
            if lines:
                samples.append((img_path, lines))

    elif args.label_format == "mask":
        for img_path in sorted(input_dir.iterdir()):
            if img_path.suffix.lower() not in _IMG_EXTS:
                continue
            if args.mask_suffix in img_path.stem:
                continue  # Skip mask files themselves.
            mask_path = input_dir / f"{img_path.stem}{args.mask_suffix}{img_path.suffix}"
            if not mask_path.exists():
                log.warning(f"Mask not found for {img_path.name} – skipped.")
                continue
            lines = mask_to_yolo(mask_path, args.mask_class_id, args.min_area_px)
            if lines:
                samples.append((img_path, lines))
            else:
                log.warning(f"No objects detected in mask for {img_path.name} – skipped.")

    elif args.label_format == "coco":
        coco_path = input_dir / args.coco_json
        if not coco_path.exists():
            log.error(f"COCO JSON not found: {coco_path}")
            sys.exit(1)
        coco_map = coco_to_yolo(coco_path)
        for filename, lines in coco_map.items():
            img_path = input_dir / filename
            if img_path.exists() and lines:
                samples.append((img_path, lines))

    if not samples:
        log.error(
            "No valid (image, label) pairs collected. "
            "Check --input_data_dir and --label_format."
        )
        sys.exit(1)

    log.info(f"Collected {len(samples)} labelled samples.")

    # ── Train / val split ─────────────────────────────────────────────────
    random.seed(args.seed)
    random.shuffle(samples)
    cut = int(len(samples) * args.split_ratio)
    splits = {"train": samples[:cut], "val": samples[cut:]}

    for split, subset in splits.items():
        log.info(f"  {split}: {len(subset)} samples")
        for img_path, label_lines in subset:
            copy_sample(img_path, label_lines, output_dir, split)

    write_yaml(output_dir, class_names)
    log.info("Dataset compilation complete.")


if __name__ == "__main__":
    main()
