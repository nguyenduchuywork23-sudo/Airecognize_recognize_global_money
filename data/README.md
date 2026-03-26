# Data Layout

## Detection

Use standard Ultralytics detection layout:

```text
data/detect/<dataset_name>/
  images/train
  images/val
  images/test
  labels/train
  labels/val
  labels/test
```

## Classification

Use standard image classification layout:

```text
data/classify/<task_name>/
  train/<class_name>
  val/<class_name>
  test/<class_name>
```

Suggested tasks:

- `country`
- `country_denom`

## Recommended normalization rule

- Detector labels: one class `currency` for international training.
- Classifier labels: `country_code` first, `country_denom_label` second.

