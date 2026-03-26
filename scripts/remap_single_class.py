from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite YOLO labels so every object becomes a single class.")
    parser.add_argument("--input-dir", required=True, help="Source YOLO label directory.")
    parser.add_argument("--output-dir", required=True, help="Destination label directory.")
    parser.add_argument("--target-class", type=int, default=0, help="Class id assigned to every box.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for label_path in sorted(input_dir.rglob("*.txt")):
        rel = label_path.relative_to(input_dir)
        dst = output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        new_lines = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            parts[0] = str(args.target_class)
            new_lines.append(" ".join(parts))
        dst.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")


if __name__ == "__main__":
    main()

