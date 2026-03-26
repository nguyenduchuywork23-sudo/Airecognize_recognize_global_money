from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detector then classifier on the detected currency crops.")
    parser.add_argument("--detect-model", required=True, help="Detection model path.")
    parser.add_argument("--classify-model", required=True, help="Classification model path.")
    parser.add_argument("--source", required=True, help="Image, directory, video, or glob source.")
    parser.add_argument("--device", default="0", help="CUDA device id or cpu.")
    parser.add_argument("--detect-imgsz", type=int, default=640)
    parser.add_argument("--classify-imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output-dir", default="outputs/predict_two_stage")
    return parser.parse_args()


def draw_prediction(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle(box, outline="red", width=3)
    text_y = max(0, y1 - 18)
    draw.text((x1, text_y), text, fill="red")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLO(args.detect_model)
    classifier = YOLO(args.classify_model)
    detect_results = detector.predict(
        source=args.source,
        device=args.device,
        imgsz=args.detect_imgsz,
        conf=args.conf,
        save=False,
        verbose=False,
    )

    for result in detect_results:
        source_path = Path(result.path)
        image = Image.fromarray(result.orig_img[:, :, ::-1]).convert("RGB")
        draw = ImageDraw.Draw(image)
        detections = []
        for det_idx, box in enumerate(result.boxes.xyxy.tolist()):
            x1, y1, x2, y2 = [int(v) for v in box]
            crop = image.crop((x1, y1, x2, y2))
            cls_result = classifier.predict(
                source=crop,
                device=args.device,
                imgsz=args.classify_imgsz,
                save=False,
                verbose=False,
            )[0]
            top1 = int(cls_result.probs.top1)
            label = str(cls_result.names[top1])
            score = float(cls_result.probs.top1conf)
            text = f"{label} {score:.2f}"
            draw_prediction(draw, (x1, y1, x2, y2), text)
            detections.append(
                {
                    "box": [x1, y1, x2, y2],
                    "classification_label": label,
                    "classification_confidence": score,
                    "detection_confidence": float(result.boxes.conf[det_idx]),
                }
            )

        annotated_path = output_dir / f"{source_path.stem}_annotated.jpg"
        json_path = output_dir / f"{source_path.stem}_predictions.json"
        image.save(annotated_path, quality=95)
        json_path.write_text(json.dumps({"source": str(source_path), "detections": detections}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
