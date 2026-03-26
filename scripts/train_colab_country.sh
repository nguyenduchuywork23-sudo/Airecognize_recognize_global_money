#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-data/classify/international_country_colab}"
MODEL_NAME="${2:-yolo26n-cls.pt}"
EPOCHS="${3:-40}"
BATCH="${4:-32}"
RUN_NAME="${5:-international_country_colab_yolo26n}"

python scripts/train_country_classifier.py \
  --data "${DATA_ROOT}" \
  --model "${MODEL_NAME}" \
  --epochs "${EPOCHS}" \
  --imgsz 320 \
  --batch "${BATCH}" \
  --workers 2 \
  --name "${RUN_NAME}" \
  --run-val
