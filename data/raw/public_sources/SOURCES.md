# Public Sources

Downloaded into `data/raw/public_sources`:

- `bangladesh_github`
  - Source: https://github.com/nsojib/Bangla-Money-Dataset
  - License: CC0-1.0
- `indonesia_github`
  - Source: https://github.com/mkaspulanwar/rupiah-banknotes-dataset
  - License: MIT
- `saudi_hf`
  - Source: https://huggingface.co/datasets/gfbati/alfloos
  - License tag on dataset card: `creativeml-openrail-m`
- `thailand_hf`
  - Source: https://huggingface.co/datasets/paowick/Banknote_thai
  - License: no explicit license tag visible on the dataset card at download time
- `india_hf`
  - Source: https://huggingface.co/datasets/outlierzoe/INDIAN-CURRENCY-MERGE
  - License: no explicit license tag visible on the dataset card at download time
- `vnm_money_rf_v1`
  - Source: https://universe.roboflow.com/kos-m9ngr/money-oci3y/dataset/1
  - License: CC BY 4.0
  - Local archive expected by the Colab prep flow: `Money.v1i.yolo26.zip`
- `usd_universe_currency_rf_v2`
  - Source: https://universe.roboflow.com/mohammed-abdel-tawab-m3c8j/universe-currency-nzpuc
  - Version page used: https://universe.roboflow.com/mohammed-abdel-tawab-m3c8j/universe-currency-nzpuc/dataset/2
  - License: Public Domain
  - Notes: mixed Egypt + USD dataset; project config keeps only USD classes
- `usd_bills_dataset_rf_v4`
  - Source: https://universe.roboflow.com/da-currency-recognition/bills-dataset
  - Version page used: https://universe.roboflow.com/da-currency-recognition/bills-dataset/dataset/4
  - License: CC BY 4.0
  - Notes: mixed PHP + USD dataset; project config keeps only USD classes
- `rub_moneycount_detector_rf_v1`
  - Source: https://universe.roboflow.com/moneycount-hdbri/detector-csjro
  - License: CC BY 4.0
  - Notes: Russian ruble + kopeck detector
- `cny_asian_currency_rf_v1`
  - Source: https://universe.roboflow.com/asian-currency/currency-detection-cfayt
  - License: CC BY 4.0
  - Notes: mixed Asian currency dataset; project config keeps only Chinese yuan classes

Notes:

- `india_hf` is used through a YOLO detection dataset and then cropped into `country_code` classification samples.
- `bangladesh_github`, `indonesia_github`, `saudi_hf`, and `thailand_hf` are used as image-folder style inputs.
