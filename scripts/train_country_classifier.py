from __future__ import annotations

import argparse

from ultralytics import YOLO

from train_classify import ResizeClassificationTrainer, ResizeClassificationValidator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the international country_code classifier.")
    parser.add_argument("--data", default="data/classify/international_country", help="Country classification dataset root.")
    parser.add_argument("--model", default="yolo26n-cls.pt", help="Pretrained classification checkpoint.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", default="runs/classify")
    parser.add_argument("--name", default="international_country_cls")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--run-val", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        trainer=ResizeClassificationTrainer,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        cache=args.cache,
        fliplr=0.5,
        flipud=0.15,
        hsv_h=0.02,
        hsv_s=0.2,
        hsv_v=0.2,
        erasing=0.2,
    )
    if args.run_val:
        model.val(
            data=args.data,
            validator=ResizeClassificationValidator,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
        )


if __name__ == "__main__":
    main()
