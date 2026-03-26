from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a YOLO zip dataset into a target directory.")
    parser.add_argument("--archive", required=True, help="Path to the zip archive.")
    parser.add_argument("--output-dir", required=True, help="Directory to extract into.")
    parser.add_argument("--overwrite", action="store_true", help="Remove the output directory first if it exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_path = Path(args.archive).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path = output_dir / ".extracted"
    if marker_path.exists() and not args.overwrite:
        print(f"skip existing extraction: {output_dir}")
        return

    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(output_dir)

    marker_path.write_text("ok\n", encoding="utf-8")
    print(f"extracted: {archive_path} -> {output_dir}")


if __name__ == "__main__":
    main()
