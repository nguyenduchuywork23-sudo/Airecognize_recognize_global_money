from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_CROP_SIZE = 10


@dataclass(frozen=True)
class AssetJob:
    kind: str
    dataset_name: str
    split: str
    target: str
    source_path: str
    source_class_name: str
    uid: str
    x1: int | None = None
    y1: int | None = None
    x2: int | None = None
    y2: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a merged international country_code classification dataset.")
    parser.add_argument("--manifest", required=True, help="Path to the manifest YAML.")
    parser.add_argument("--output-root", default=None, help="Optional override for manifest output_root.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_relative(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (base_dir / path).resolve()


def stable_uid(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def image_dir_to_label_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    for idx, part in enumerate(parts):
        if part == "images":
            parts[idx] = "labels"
            return Path(*parts)
    raise ValueError(f"Could not infer label directory from: {image_dir}")


def resolve_yolo_split(dataset_yaml: Path, dataset_cfg: dict, split_value: str) -> Path:
    base = Path(dataset_cfg.get("path", dataset_yaml.parent))
    if not base.is_absolute():
        cwd_base = (Path.cwd() / base).resolve()
        if cwd_base.exists():
            base = cwd_base
        else:
            base = (dataset_yaml.parent / base).resolve()
    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path
    return (base / split_path).resolve()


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


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTS:
            yield path


def split_by_ratios(paths: list[Path], ratios: dict[str, float]) -> dict[str, list[Path]]:
    total = len(paths)
    train_count = int(total * ratios["train"])
    val_count = int(total * ratios["val"])
    test_count = total - train_count - val_count
    return {
        "train": paths[:train_count],
        "val": paths[train_count : train_count + val_count],
        "test": paths[train_count + val_count : train_count + val_count + test_count],
    }


def sample_jobs(jobs: list[AssetJob], limit: int | None, rng: random.Random, key_fields: tuple[str, ...]) -> list[AssetJob]:
    if not limit or limit <= 0:
        return jobs
    grouped: dict[tuple[str, ...], list[AssetJob]] = defaultdict(list)
    for job in jobs:
        key = tuple(str(getattr(job, field)) for field in key_fields)
        grouped[key].append(job)
    sampled: list[AssetJob] = []
    for group_jobs in grouped.values():
        if len(group_jobs) > limit:
            sampled.extend(rng.sample(group_jobs, limit))
        else:
            sampled.extend(group_jobs)
    return sampled


def collect_yolo_detection_jobs(entry: dict, manifest_path: Path, target_column: str, skip_missing: bool) -> list[AssetJob]:
    dataset_yaml = resolve_relative(manifest_path.parent, entry["dataset_yaml"])
    label_map_csv = resolve_relative(manifest_path.parent, entry["label_map_csv"])
    if not dataset_yaml.exists() or not label_map_csv.exists():
        if skip_missing:
            print(f"skip_missing: {entry['name']}")
            return []
        raise FileNotFoundError(entry["name"])

    dataset_cfg = load_yaml(dataset_yaml)
    mapping = pd.read_csv(label_map_csv).set_index("class_id")
    jobs: list[AssetJob] = []
    for split in ("train", "val", "test"):
        split_value = dataset_cfg.get(split)
        if not split_value:
            continue
        image_dir = resolve_yolo_split(dataset_yaml, dataset_cfg, split_value)
        label_dir = image_dir_to_label_dir(image_dir)
        if not image_dir.exists() or not label_dir.exists():
            if skip_missing:
                print(f"skip_missing split: {entry['name']} -> {split}")
                continue
            raise FileNotFoundError(f"{entry['name']} {split}")

        for image_path in iter_images(image_dir):
            relative = image_path.relative_to(image_dir).with_suffix(".txt")
            label_path = label_dir / relative
            if not label_path.exists():
                continue
            with Image.open(image_path) as image:
                width, height = image.size
            for idx, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                class_id, x1, y1, x2, y2 = yolo_to_box(line, width, height)
                if class_id not in mapping.index:
                    continue
                row = mapping.loc[class_id]
                target = str(row[target_column])
                source_class_name = str(row["source_class_name"])
                uid = stable_uid(entry["name"], image_path, idx, x1, y1, x2, y2, target)
                jobs.append(
                    AssetJob(
                        kind="crop",
                        dataset_name=entry["name"],
                        split=split,
                        target=target,
                        source_path=str(image_path),
                        source_class_name=source_class_name,
                        uid=uid,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )
    return jobs


def collect_image_folder_jobs(
    entry: dict,
    manifest_path: Path,
    target_column: str,
    split_ratios: dict[str, float],
    rng: random.Random,
    skip_missing: bool,
) -> list[AssetJob]:
    root = resolve_relative(manifest_path.parent, entry["root"])
    folder_map_csv = resolve_relative(manifest_path.parent, entry["folder_map_csv"])
    if not root.exists() or not folder_map_csv.exists():
        if skip_missing:
            print(f"skip_missing: {entry['name']}")
            return []
        raise FileNotFoundError(entry["name"])

    layout = entry.get("layout", "class_only")
    mapping = pd.read_csv(folder_map_csv, dtype=str).set_index("source_class_name")
    include_dirs = set(entry.get("include_dirs", []))
    exclude_dirs = set(entry.get("exclude_dirs", []))
    split_dir_map = entry.get("split_dir_map", {})
    repartition_existing_splits = bool(entry.get("repartition_existing_splits", False))
    repartition_split_ratios = entry.get("repartition_split_ratios", split_ratios)
    jobs: list[AssetJob] = []

    if layout == "split_class":
        if repartition_existing_splits:
            pooled_images: dict[str, list[Path]] = defaultdict(list)
            for split in ("train", "val", "test"):
                split_root = root / split_dir_map.get(split, split)
                if not split_root.exists():
                    continue
                class_dirs = [path for path in split_root.iterdir() if path.is_dir() and not path.name.startswith(".")]
                if include_dirs:
                    class_dirs = [path for path in class_dirs if path.name in include_dirs]
                if exclude_dirs:
                    class_dirs = [path for path in class_dirs if path.name not in exclude_dirs]
                for class_dir in sorted(class_dirs):
                    if class_dir.name not in mapping.index:
                        continue
                    pooled_images[class_dir.name].extend(iter_images(class_dir))

            for class_name, images in sorted(pooled_images.items()):
                row = mapping.loc[class_name]
                target = str(row[target_column])
                images = list(images)
                rng.shuffle(images)
                split_paths = split_by_ratios(images, repartition_split_ratios)
                for split, split_images in split_paths.items():
                    for image_path in split_images:
                        uid = stable_uid(entry["name"], image_path, target, split)
                        jobs.append(
                            AssetJob(
                                kind="file",
                                dataset_name=entry["name"],
                                split=split,
                                target=target,
                                source_path=str(image_path),
                                source_class_name=class_name,
                                uid=uid,
                            )
                        )
            return jobs

        for split in ("train", "val", "test"):
            split_root = root / split_dir_map.get(split, split)
            if not split_root.exists():
                continue
            class_dirs = [path for path in split_root.iterdir() if path.is_dir() and not path.name.startswith(".")]
            if include_dirs:
                class_dirs = [path for path in class_dirs if path.name in include_dirs]
            if exclude_dirs:
                class_dirs = [path for path in class_dirs if path.name not in exclude_dirs]
            for class_dir in sorted(class_dirs):
                if class_dir.name not in mapping.index:
                    continue
                row = mapping.loc[class_dir.name]
                target = str(row[target_column])
                for image_path in iter_images(class_dir):
                    uid = stable_uid(entry["name"], image_path, target)
                    jobs.append(
                        AssetJob(
                            kind="file",
                            dataset_name=entry["name"],
                            split=split,
                            target=target,
                            source_path=str(image_path),
                            source_class_name=class_dir.name,
                            uid=uid,
                        )
                    )
    elif layout == "class_only":
        class_dirs = [path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")]
        if include_dirs:
            class_dirs = [path for path in class_dirs if path.name in include_dirs]
        if exclude_dirs:
            class_dirs = [path for path in class_dirs if path.name not in exclude_dirs]
        for class_dir in sorted(class_dirs):
            if class_dir.name not in mapping.index:
                continue
            row = mapping.loc[class_dir.name]
            target = str(row[target_column])
            images = list(iter_images(class_dir))
            rng.shuffle(images)
            split_paths = split_by_ratios(images, split_ratios)
            for split, split_images in split_paths.items():
                for image_path in split_images:
                    uid = stable_uid(entry["name"], image_path, target, split)
                    jobs.append(
                        AssetJob(
                            kind="file",
                            dataset_name=entry["name"],
                            split=split,
                            target=target,
                            source_path=str(image_path),
                            source_class_name=class_dir.name,
                            uid=uid,
                        )
                    )
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    return jobs


def materialize_job(job: AssetJob, output_root: Path, copy_mode: str) -> dict | None:
    target_dir = output_root / job.split / job.target
    target_dir.mkdir(parents=True, exist_ok=True)

    source_path = Path(job.source_path)
    if job.kind == "crop":
        if None in (job.x1, job.y1, job.x2, job.y2):
            return None
        if job.x2 <= job.x1 or job.y2 <= job.y1:
            return None
        output_path = target_dir / f"{job.dataset_name}_{job.uid}.jpg"
        if not output_path.exists():
            with Image.open(source_path) as image:
                rgb = image.convert("RGB")
                crop = rgb.crop((job.x1, job.y1, job.x2, job.y2))
                if crop.width < MIN_CROP_SIZE or crop.height < MIN_CROP_SIZE:
                    return None
                crop.save(output_path, quality=95)
    else:
        output_path = target_dir / f"{job.dataset_name}_{job.uid}{source_path.suffix.lower()}"
        if not output_path.exists():
            if copy_mode == "hardlink":
                output_path.hardlink_to(source_path)
            else:
                shutil.copy2(source_path, output_path)

    return {
        **asdict(job),
        "output_path": str(output_path),
        "country_code": job.target,
        "source_dataset": job.dataset_name,
    }


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = load_yaml(manifest_path)
    output_value = Path(args.output_root or manifest["output_root"])
    output_root = output_value if output_value.is_absolute() else (Path.cwd() / output_value).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(manifest.get("seed", 42)))
    target_column = manifest.get("target_column", "country_code")
    split_ratios = manifest.get("default_split_ratios", {"train": 0.8, "val": 0.1, "test": 0.1})
    copy_mode = manifest.get("copy_mode", "copy")
    skip_missing = bool(manifest.get("skip_missing", True))

    all_jobs: list[AssetJob] = []
    for entry in manifest.get("datasets", []):
        if not entry.get("enabled", False):
            continue
        kind = entry["kind"]
        if kind == "yolo_detection":
            jobs = collect_yolo_detection_jobs(entry, manifest_path, target_column, skip_missing)
        elif kind == "image_folder":
            jobs = collect_image_folder_jobs(entry, manifest_path, target_column, split_ratios, rng, skip_missing)
        else:
            raise ValueError(f"Unsupported kind: {kind}")
        jobs = sample_jobs(jobs, entry.get("max_per_target_per_split"), rng, ("dataset_name", "split", "target"))
        all_jobs.extend(jobs)

    all_jobs = sample_jobs(all_jobs, manifest.get("global_max_per_target_per_split"), rng, ("split", "target"))
    records = [record for job in all_jobs if (record := materialize_job(job, output_root, copy_mode)) is not None]
    metadata_df = pd.DataFrame.from_records(records)

    metadata_path = output_root / "metadata.csv"
    distribution_path = output_root / "class_distribution.csv"
    dataset_breakdown_path = output_root / "dataset_breakdown.csv"

    if metadata_df.empty:
        metadata_df.to_csv(metadata_path, index=False)
        pd.DataFrame(columns=["split", "country_code", "count"]).to_csv(distribution_path, index=False)
        pd.DataFrame(columns=["split", "country_code", "source_dataset", "count"]).to_csv(dataset_breakdown_path, index=False)
        print("No samples were materialized. Check manifest paths and enabled datasets.")
        return

    distribution_df = (
        metadata_df.groupby(["split", "country_code"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["split", "country_code"])
    )
    dataset_breakdown_df = (
        metadata_df.groupby(["split", "country_code", "source_dataset"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["split", "country_code", "source_dataset"])
    )

    metadata_df.to_csv(metadata_path, index=False)
    distribution_df.to_csv(distribution_path, index=False)
    dataset_breakdown_df.to_csv(dataset_breakdown_path, index=False)
    print(f"metadata: {metadata_path}")
    print(f"class_distribution: {distribution_path}")
    print(f"dataset_breakdown: {dataset_breakdown_path}")


if __name__ == "__main__":
    main()
