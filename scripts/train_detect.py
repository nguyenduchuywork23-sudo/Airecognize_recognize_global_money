from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO detector for currency detection.")
    parser.add_argument("--data", required=True, help="Path to Ultralytics detection dataset YAML.")
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained detection checkpoint.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="currency_detect")
    parser.add_argument("--cache", action="store_true", help="Cache images in RAM if possible.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        cache=args.cache,
        pretrained=True,
        amp=True,
        cos_lr=True,
        close_mosaic=10,
    )


if __name__ == "__main__":
    main()
