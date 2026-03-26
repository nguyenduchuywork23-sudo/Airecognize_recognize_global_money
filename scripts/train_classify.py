from __future__ import annotations

import argparse

import torch
import torchvision.transforms as T
from ultralytics import YOLO
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator


class ResizeClassificationDataset(ClassificationDataset):
    """Keep the full banknote or coin visible instead of using crop-heavy defaults."""

    def __init__(self, root: str, args, augment: bool = False, prefix: str = ""):
        super().__init__(root, args, augment, prefix)
        size = (args.imgsz, args.imgsz)
        train_transforms = T.Compose(
            [
                T.Resize(size),
                T.RandomHorizontalFlip(p=args.fliplr),
                T.RandomVerticalFlip(p=args.flipud),
                T.RandAugment(interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(
                    brightness=args.hsv_v,
                    contrast=args.hsv_v,
                    saturation=args.hsv_s,
                    hue=args.hsv_h,
                ),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
                T.RandomErasing(p=args.erasing, inplace=True),
            ]
        )
        val_transforms = T.Compose(
            [
                T.Resize(size),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
            ]
        )
        self.torch_transforms = train_transforms if augment else val_transforms


class ResizeClassificationTrainer(ClassificationTrainer):
    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        return ResizeClassificationDataset(root=img_path, args=self.args, augment=mode == "train", prefix=mode)


class ResizeClassificationValidator(ClassificationValidator):
    def build_dataset(self, img_path: str, mode: str = "train"):
        return ResizeClassificationDataset(root=img_path, args=self.args, augment=mode == "train", prefix=self.args.split)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO classifier for currency country or denomination classes.")
    parser.add_argument("--data", required=True, help="Classification dataset root.")
    parser.add_argument("--model", default="yolo26n-cls.pt", help="Pretrained classification checkpoint.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", default="runs/classify")
    parser.add_argument("--name", default="country_cls")
    parser.add_argument("--run-val", action="store_true", help="Run standalone validation after training.")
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
