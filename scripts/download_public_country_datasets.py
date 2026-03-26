from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


HF_ZIP_SOURCES = {
    "bhutan_hf": {
        "repo_id": "Chimmi/Bhutanese-Currency",
        "filename": "Dataset.zip",
        "dest_dir": "bhutan_hf",
    },
    "india_hf": {
        "repo_id": "outlierzoe/INDIAN-CURRENCY-MERGE",
        "filename": "indian_currency_merge.zip",
        "dest_dir": "india_hf",
    },
}

HF_SNAPSHOT_SOURCES = {
    "saudi_hf": {
        "repo_id": "gfbati/alfloos",
        "allow_patterns": ["Images Dataset/**", "README.md"],
        "dest_dir": "saudi_hf",
    },
    "thailand_hf": {
        "repo_id": "paowick/Banknote_thai",
        "allow_patterns": ["training/**", "validation/**"],
        "dest_dir": "thailand_hf",
    },
}

GITHUB_SOURCES = {
    "indonesia_github": {
        "repo_url": "https://github.com/mkaspulanwar/rupiah-banknotes-dataset.git",
        "dest_dir": "indonesia_github",
    },
    "bangladesh_github": {
        "repo_url": "https://github.com/nsojib/Bangla-Money-Dataset.git",
        "dest_dir": "bangladesh_github",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public currency datasets for country classification.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["indonesia_github", "bangladesh_github", "saudi_hf", "thailand_hf", "india_hf"],
        help="Source keys to download.",
    )
    parser.add_argument("--output-root", default="data/raw/public_sources", help="Root directory for downloaded datasets.")
    return parser.parse_args()


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    extract_marker = dest_dir / ".extracted"
    if extract_marker.exists():
        return
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(dest_dir)
    extract_marker.write_text("ok\n", encoding="utf-8")


def clone_repo(repo_url: str, dest_dir: Path) -> None:
    if dest_dir.exists():
        print(f"skip existing git repo: {dest_dir}")
        return
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(dest_dir)], check=True)
    git_dir = dest_dir / ".git"
    if git_dir.exists():
        def onerror(func, path, exc_info):
            os.chmod(path, 0o666)
            func(path)

        shutil.rmtree(git_dir, onexc=onerror)


def download_hf_zip(repo_id: str, filename: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        local_dir=str(dest_dir),
    )
    extract_zip(Path(zip_path), dest_dir)


def download_hf_snapshot(repo_id: str, allow_patterns: list[str], dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=allow_patterns,
        local_dir=str(dest_dir),
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    for source in args.sources:
        if source in GITHUB_SOURCES:
            cfg = GITHUB_SOURCES[source]
            clone_repo(cfg["repo_url"], output_root / cfg["dest_dir"])
            continue

        if source in HF_ZIP_SOURCES:
            cfg = HF_ZIP_SOURCES[source]
            download_hf_zip(cfg["repo_id"], cfg["filename"], output_root / cfg["dest_dir"])
            continue

        if source in HF_SNAPSHOT_SOURCES:
            cfg = HF_SNAPSHOT_SOURCES[source]
            download_hf_snapshot(cfg["repo_id"], cfg["allow_patterns"], output_root / cfg["dest_dir"])
            continue

        raise KeyError(f"Unknown source: {source}")


if __name__ == "__main__":
    main()
