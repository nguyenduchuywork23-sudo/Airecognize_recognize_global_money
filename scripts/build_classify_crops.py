from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a YOLO detection dataset into crop-based classification folders.")
    parser.add_argument("--dataset-yaml", required=True, help="Detection dataset YAML.")
    parser.add_argument("--mapping-csv", required=True, help="CSV with class_id and target columns.")
    parser.add_argument("--output-root", required=True, help="Output classification dataset root.")
    parser.add_argument("--target-column", default="country_code", help="Column used as classification folder name.")
    parser.add_argument("--min-size", type=int, default=16, help="Skip tiny crops.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(dataset_yaml: Path, config: dict, value: str) -> Path:
    base = Path(config.get("path", dataset_yaml.parent))
    if not base.is_absolute():
        base = (dataset_yaml.parent / base).resolve()
    value_path = Path(value)
    if value_path.is_absolute():
        return value_path
    return (base / value_path).resolve()


def image_dir_to_label_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    for idx, part in enumerate(parts):
        if part == "images":
            parts[idx] = "labels"
            return Path(*parts)
    raise ValueError(f"Could not infer label directory from: {image_dir}")


def yolo_to_box(line: str, width: int, height: int) -> tuple[int, int, int, int, int]:
    class_id_str, cx_str, cy_str, bw_str, bh_str = line.strip().split()[:5]
    class_id = int(float(class_id_str))
    cx = float(cx_str) * width
    cy = float(cy_str) * height
    bw = float(bw_str) * width
    bh = float(bh_str) * height
    x1 = max(0, int(cx - bw / 2))
    y1 = max(0, int(cy - bh / 2))
    x2 = min(width, int(cx + bw / 2))
    y2 = min(height, int(cy + bh / 2))
    return class_id, x1, y1, x2, y2


def iter_split_pairs(image_dir: Path, label_dir: Path):
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for image_path in sorted(image_dir.rglob("*")):
        if image_path.suffix.lower() not in image_exts:
            continue
        relative = image_path.relative_to(image_dir).with_suffix(".txt")
        label_path = label_dir / relative
        if label_path.exists():
            yield image_path, label_path


def main() -> None:
    args = parse_args()
    dataset_yaml = Path(args.dataset_yaml).resolve()
    output_root = Path(args.output_root).resolve()
    config = load_yaml(dataset_yaml)
    mapping = pd.read_csv(args.mapping_csv).set_index("class_id")
    if args.target_column not in mapping.columns:
        available = ", ".join(mapping.columns)
        raise KeyError(f"Column '{args.target_column}' not found. Available: {available}")

    for split in ("train", "val", "test"):
        split_value = config.get(split)
        if not split_value:
            continue
        image_dir = resolve_path(dataset_yaml, config, split_value)
        label_dir = image_dir_to_label_dir(image_dir)
        for image_path, label_path in iter_split_pairs(image_dir, label_dir):
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                lines = label_path.read_text(encoding="utf-8").splitlines()
                for idx, line in enumerate(lines):
                    if not line.strip():
                        continue
                    class_id, x1, y1, x2, y2 = yolo_to_box(line, width, height)
                    if (x2 - x1) < args.min_size or (y2 - y1) < args.min_size:
                        continue
                    target_name = str(mapping.loc[class_id, args.target_column])
                    crop_dir = output_root / split / target_name
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    crop = rgb.crop((x1, y1, x2, y2))
                    crop_name = f"{image_path.stem}_{idx:03d}.jpg"
                    crop.save(crop_dir / crop_name, quality=95)


if __name__ == "__main__":
    main()

