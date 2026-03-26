# Currency AI Baseline

This repository is a practical baseline for an international currency project.
It uses a two-stage pipeline:

1. Detect banknotes or coins in raw images.
2. Classify the cropped object by country or by country+denomination.

## Why this setup

- Mixed international datasets usually disagree on denomination classes.
- A single-class detector (`currency`) is easier to merge across countries.
- Country classification should run on crops, not on the full scene.
- Banknotes are rectangular, so the classifier uses `Resize` instead of the default crop-heavy pipeline.

## Recommended starting point

- Detector: `yolo26n.pt`
- Classifier: `yolo26n-cls.pt`
- GPU target: RTX 3050 4 GB

For this machine, start with `yolo26n` first. If VRAM usage is still safe, try `yolo26s` for detection.

## Dataset strategy

Use three layers:

1. Feature backbone / benchmark:
   - BankNote-Net
2. Raw-image fine-tuning:
   - Vietnam
   - India + Thailand
   - Bangladesh
   - Kazakhstan
   - Yemen
   - Ethiopia
   - World Coins
3. Unified metadata:
   - `country`
   - `country_code`
   - `currency_name`
   - `currency_code`
   - `denomination`
   - `note_or_coin`
   - `front_back`
   - `issue_version`
   - `condition`
   - `source_dataset`

## Folder layout

```text
data/
  detect/
    vnd/
      images/train
      images/val
      images/test
      labels/train
      labels/val
      labels/test
  classify/
    country/
      train/VNM
      val/VNM
      test/VNM
```

## Quick start

```powershell
.\scripts\setup_env_gpu.ps1 -PythonExe "C:\Users\Nguye\AppData\Local\Programs\Python\Python312\python.exe"
```

Important:

- `Python 3.12.10` is installed at `C:\Users\Nguye\AppData\Local\Programs\Python\Python312\python.exe`.
- `.venv-gpu` is the main environment for training on this machine.
- `.venv` still exists, but it is the CPU-only environment created from Python 3.13.
- For GPU training with PyTorch on Windows, stay on Python 3.9-3.12.

Train a detector on the Vietnam set:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\train_detect.py --data .\configs\detect\vnd_banknotes.yaml --model yolo26n.pt --epochs 80 --imgsz 640 --batch 8
```

Build the merged international `country_code` dataset from multiple sources:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\build_country_dataset.py --manifest .\configs\manifests\international_country.sample.yaml
```

Download the public sources that are trainable right now:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\download_public_country_datasets.py
```

Build the already-wired public manifest:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\build_country_dataset.py --manifest .\configs\manifests\international_country.public.yaml --output-root .\data\classify\international_country_public
```

Train the final international country classifier:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\train_country_classifier.py --data .\data\classify\international_country_public --model yolo26n-cls.pt --epochs 80 --imgsz 320 --batch 24
```

Convert a detection dataset into classifier crops grouped by country:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\build_classify_crops.py --dataset-yaml .\configs\detect\vnd_banknotes.yaml --mapping-csv .\configs\labels\vnd_label_map.csv --output-root .\data\classify\country --target-column country_code
```

Train a country classifier on the crops:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\train_classify.py --data .\data\classify\country --model yolo26n-cls.pt --epochs 60 --imgsz 320 --batch 32
```

Run the two-stage pipeline on an image or folder:

```powershell
.\.venv-gpu\Scripts\python.exe .\scripts\predict_two_stage.py --detect-model .\runs\detect\currency_detect\weights\best.pt --classify-model .\runs\classify\country_cls\weights\best.pt --source .\samples
```

## Notes for your project

- For the international detector baseline, remap all labels to a single class `currency`.
- For classification, first solve `country_code`.
- After the country model is stable, add a second classifier for `country_denom_label`.
- The Vietnam label order is preserved exactly in `configs/detect/vnd_banknotes.yaml`.
- The multi-dataset manifest is in `configs/manifests/international_country.sample.yaml`.
- The downloadable public manifest is in `configs/manifests/international_country.public.yaml`.
- The Colab-ready manifest with your `Money.v1i.yolo26.zip` VND dataset is in `configs/manifests/international_country.colab.yaml`.
- Only `vnd_local` is enabled by default right now. Turn on other datasets after you place files and fill their label maps.
- Use `configs/labels/template_detection_label_map.csv` and `configs/labels/template_folder_map.csv` as templates for the missing datasets.
- `build_country_dataset.py` writes `metadata.csv`, `class_distribution.csv`, and `dataset_breakdown.csv` into the output dataset root.
- Downloaded public-source provenance is tracked in `data/raw/public_sources/SOURCES.md`.
- If you install Python 3.12, run:

```powershell
.\scripts\setup_env_gpu.ps1 -PythonExe "C:\Path\To\Python312\python.exe"
```

## Google Colab

Notebook san de mo truc tiep tren Colab:

- `notebooks/train_international_currency_colab.ipynb`
- Open in Colab:
  `https://colab.research.google.com/github/nguyenduchuywork23-sudo/Airecognize_recognize_global_money/blob/main/notebooks/train_international_currency_colab.ipynb`

Upload this project folder and `Money.v1i.yolo26.zip` into the Colab runtime or Google Drive, then run:

```bash
bash scripts/setup_env_colab.sh
bash scripts/prepare_colab_country_data.sh Money.v1i.yolo26.zip
bash scripts/train_colab_country.sh data/classify/international_country_colab yolo26n-cls.pt 40 32
```

What this does:

- downloads the public country datasets from GitHub and Hugging Face
- extracts your VND Roboflow zip into `data/raw/public_sources/vnm_money_rf_v1`
- auto-detects the Roboflow zips you placed in the project root for USD, RUB, and CNY
- builds the merged country-classification dataset using `configs/manifests/international_country.colab.yaml`
- trains the country classifier with `YOLO26n-cls`

If you want a stronger Colab run and the GPU has headroom, switch `yolo26n-cls.pt` to `yolo26s-cls.pt` and lower batch size if needed.

Optional archive overrides:

```bash
USD_ARCHIVE="UNiverse-Currency.v2i.yolo26.zip" \
USD_ALT_ARCHIVE="bills-dataset.v4i.yolo26.zip" \
RUB_ARCHIVE="Detector.v1i.yolo26.zip" \
CNY_ARCHIVE="Currency Detection.v1i.yolo26.zip" \
bash scripts/prepare_colab_country_data.sh Money.v1i.yolo26.zip
```

Roboflow public export for these optional datasets was returning `403` in headless CLI checks during setup, so the intended flow is: download the YOLO26 zip in your browser, place it in the project root, then let the prep script auto-detect it.

Suggested sources:

- USD: `UNiverse-Currency v2` on Roboflow Universe
- USD extra: `bills-dataset v4` on Roboflow Universe
- RUB: `Detector` by `MoneyCount` on Roboflow Universe
- CNY: `Currency Detection` by `Asian Currency` on Roboflow Universe
