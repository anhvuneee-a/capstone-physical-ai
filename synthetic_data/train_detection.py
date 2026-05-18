"""
train_detection.py
──────────────────
Fine-tune YOLOv8 on the compiled capstone synthetic dataset, run post-training
validation on the best checkpoint, and optionally export weights to ONNX or
TensorRT so the ROS 2 policy node can load them without Python overhead.

Model size vs. accuracy / speed trade-off
  yolov8n  – fastest  (good for latency-sensitive ROS 2 nodes on edge hardware)
  yolov8s  – balanced
  yolov8m  – good accuracy
  yolov8l  – high accuracy
  yolov8x  – highest accuracy, slowest

Typical usage
─────────────
  # Quick sanity-check run
  python train_detection.py \\
      --data_yaml data/yolo_dataset/dataset.yaml \\
      --model_weights yolov8n.pt \\
      --epochs 5 --batch 8

  # Full training run with export
  python train_detection.py \\
      --data_yaml data/yolo_dataset/dataset.yaml \\
      --model_weights yolov8m.pt \\
      --epochs 200 --batch 16 --img_size 640 \\
      --export_format onnx engine

  # Resume interrupted run
  python train_detection.py \\
      --data_yaml data/yolo_dataset/dataset.yaml \\
      --resume
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on the capstone synthetic dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Required
    p.add_argument("--data_yaml", required=True,
                   help="Path to dataset.yaml produced by compile_dataset.py.")

    # Model
    # TODO: Change to yolov8s/m/l/x.pt for higher accuracy at the cost of speed.
    p.add_argument("--model_weights", default="yolov8n.pt",
                   help="COCO-pretrained checkpoint or local .pt path to resume.")

    # Core hyper-parameters
    p.add_argument("--epochs",   type=int,   default=100,  help="Training epochs.")
    p.add_argument("--batch",    type=int,   default=16,
                   help="Batch size. Use -1 to enable AutoBatch.")
    p.add_argument("--img_size", type=int,   default=640,  help="Input image size (square).")

    # Optimiser / LR schedule
    p.add_argument("--lr0",          type=float, default=0.01,   help="Initial learning rate.")
    p.add_argument("--lrf",          type=float, default=0.01,   help="Final LR = lr0 × lrf.")
    p.add_argument("--momentum",     type=float, default=0.937,  help="SGD momentum / Adam beta1.")
    p.add_argument("--weight_decay", type=float, default=0.0005, help="Optimizer weight decay.")
    p.add_argument("--cos_lr",       action="store_true",
                   help="Use cosine annealing instead of linear LR decay.")
    p.add_argument("--warmup_epochs", type=float, default=3.0,
                   help="Warm-up epochs at the start of training.")

    # Augmentation
    p.add_argument("--mosaic", type=float, default=1.0,
                   help="Mosaic augmentation probability (0.0 to disable).")
    p.add_argument("--mixup",  type=float, default=0.0,
                   help="MixUp augmentation probability (0.0 to disable).")
    # TODO: Tune domain-specific augmentation strengths for your synthetic data:
    #   --degrees 10.0 --translate 0.1 --scale 0.5 --fliplr 0.5

    # Regularisation
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Dropout rate applied to the detection head (0 = off).")

    # Compute
    p.add_argument("--workers", type=int, default=8,
                   help="DataLoader worker threads.")
    p.add_argument("--device",  default="",
                   help="Device string: '0', '0,1', 'cpu', or '' for auto-detect.")

    # Early stopping
    p.add_argument("--patience", type=int, default=50,
                   help="Epochs without mAP improvement before stopping. 0 = disabled.")

    # Experiment management
    p.add_argument("--project", default="runs/capstone_detect",
                   help="Root directory for all training run outputs.")
    p.add_argument("--name",    default="exp",
                   help="Sub-directory name for this particular run.")
    p.add_argument("--resume",  action="store_true",
                   help="Resume training from the last checkpoint in --project/--name.")

    # Post-training export
    p.add_argument("--export_format", nargs="*", default=[],
                   choices=["onnx", "engine", "torchscript", "coreml"],
                   help="Export best weights after training. 'engine' = TensorRT.")
    p.add_argument("--half", action="store_true",
                   help="Export with FP16 precision (requires compatible GPU).")
    return p


# ── Helpers ────────────────────────────────────────────────────────────────

def log_system_info() -> None:
    log.info(f"PyTorch {torch.__version__}  |  CUDA available: {torch.cuda.is_available()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        log.info(f"  GPU {i}: {props.name}  ({props.total_memory / 1e9:.1f} GB)")


def resolve_device(device_arg: str) -> str:
    if device_arg:
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()
    log_system_info()

    data_yaml = Path(args.data_yaml)
    if not data_yaml.exists():
        log.error(f"dataset.yaml not found: {data_yaml}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    device = resolve_device(args.device)
    log.info(f"Training device: {device}")

    # ── Train ─────────────────────────────────────────────────────────────
    log.info(f"Loading weights: {args.model_weights}")
    model = YOLO(args.model_weights)

    log.info("Starting training …")
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.img_size,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        cos_lr=args.cos_lr,
        warmup_epochs=args.warmup_epochs,
        mosaic=args.mosaic,
        mixup=args.mixup,
        dropout=args.dropout,
        workers=args.workers,
        device=device,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
        # TODO: Add domain-specific augmentation overrides here, for example:
        # degrees=10.0, translate=0.1, scale=0.5,
        # hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    log.info(f"Training complete. Best weights → {best_weights}")

    # ── Validate ──────────────────────────────────────────────────────────
    log.info("Validating best checkpoint on the val split …")
    val_model = YOLO(str(best_weights))
    metrics = val_model.val(data=str(data_yaml), imgsz=args.img_size, device=device)
    log.info(
        f"mAP@0.5: {metrics.box.map50:.4f}  |  "
        f"mAP@0.5:0.95: {metrics.box.map:.4f}  |  "
        f"Precision: {metrics.box.mp:.4f}  |  "
        f"Recall: {metrics.box.mr:.4f}"
    )

    # ── Export ────────────────────────────────────────────────────────────
    for fmt in args.export_format:
        log.info(f"Exporting to {fmt.upper()} …")
        try:
            val_model.export(
                format=fmt,
                imgsz=args.img_size,
                device=device,
                half=args.half,
                # TODO: For TensorRT (engine) set workspace=4 (GB).
                #       Add int8=True only if you have a calibration dataset.
            )
            log.info(f"  {fmt.upper()} export saved alongside best.pt")
        except Exception as exc:
            log.warning(f"  Export to {fmt} failed: {exc}")

    log.info("All done.")


if __name__ == "__main__":
    main()
