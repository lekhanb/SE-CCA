# SE-CCA — Skin Lesion Detection Dataset Metadata & Pipeline

This repository contains the dataset metadata, ground-truth/tabular CSVs, cleaning/split reports, and preprocessing/training scripts for the **HAM10000** and **ISIC 2019** skin lesion classification project.

## Included Data
- `dataset/HAM10000 dataset/`
  - `HAM10000_metadata.csv`
  - `hmnist_28_28_L.csv`, `hmnist_28_28_RGB.csv`, `hmnist_8_8_L.csv`, `hmnist_8_8_RGB.csv`
- `dataset/isic dataset/`
  - `ISIC_2019_Training_GroundTruth.csv`
  - `ISIC_2019_Training_Metadata.csv`
- `reports/` — dataset cleaning, duplicate analysis, class distribution, and train/val/test split CSVs and plots.
- `*.py` — dataset preparation, deduplication, training, evaluation, and OOD calibration scripts.

> **Note on Raw Images:** Full-resolution raw images (`HAM10000_images_part_1/`, `HAM10000_images_part_2/`, `ISIC_2019_Training_Input/`, `ISIC_2019_Training_Input.zip`, and `cleaned_dataset/`) total ~22.5 GB and exceed GitHub's 100 MB per-file and 2 GB per-push limits, so they are excluded from Git via `.gitignore`.
