#!/usr/bin/env bash
set -euo pipefail

ARCHIVE_PATH="${1:-Money.v1i.yolo26.zip}"
OUTPUT_ROOT="${2:-data/raw/public_sources}"
MANIFEST_PATH="${3:-configs/manifests/international_country.colab.yaml}"
CLASSIFY_ROOT="${4:-data/classify/international_country_colab}"
USD_ARCHIVE="${USD_ARCHIVE:-UNiverse-Currency.v2i.yolo26.zip}"
USD_ALT_ARCHIVE="${USD_ALT_ARCHIVE:-bills-dataset.v4i.yolo26.zip}"
RUB_ARCHIVE="${RUB_ARCHIVE:-Detector.v1i.yolo26.zip}"
CNY_ARCHIVE="${CNY_ARCHIVE:-Currency Detection.v1i.yolo26.zip}"

extract_if_present() {
  local archive_path="$1"
  local output_dir="$2"
  if [[ -n "${archive_path}" && -f "${archive_path}" ]]; then
    python scripts/extract_zip_dataset.py \
      --archive "${archive_path}" \
      --output-dir "${output_dir}" \
      --overwrite
  fi
}

python scripts/download_public_country_datasets.py
python scripts/extract_zip_dataset.py \
  --archive "${ARCHIVE_PATH}" \
  --output-dir "${OUTPUT_ROOT}/vnm_money_rf_v1" \
  --overwrite
extract_if_present "${USD_ARCHIVE}" "${OUTPUT_ROOT}/usd_universe_currency_rf_v2"
extract_if_present "${USD_ALT_ARCHIVE}" "${OUTPUT_ROOT}/usd_bills_dataset_rf_v4"
extract_if_present "${RUB_ARCHIVE}" "${OUTPUT_ROOT}/rub_moneycount_detector_rf_v1"
extract_if_present "${CNY_ARCHIVE}" "${OUTPUT_ROOT}/cny_asian_currency_rf_v1"
rm -rf "${CLASSIFY_ROOT}"
python scripts/build_country_dataset.py \
  --manifest "${MANIFEST_PATH}" \
  --output-root "${CLASSIFY_ROOT}"
