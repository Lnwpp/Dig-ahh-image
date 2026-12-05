# Chest X-ray Quality Classifier — Part C: Deep Learning (M2 & M3)

Five-class Chest X-ray (CXR) image quality classification (`good`, `noise`, `blur`, `dark`, `jpeg`) built on the Shenzhen CXR dataset contract. This repository provides the **Part C (Deep Learning)** pipeline comparing two ResNet18 (`IMAGENET1K_V1`) variants:

- **M2 (Global Resize)**: Resizes the entire `1024px` CXR to `224×224` before classification.
- **M3 (Native-Resolution Crop)**: Trains on `RandomCrop(224)` from `1024px` images and evaluates with deterministic `FiveCrop(224)` probability averaging.

## Shared Team Contract (`cxr/`)

```text
cxr/
├── raw_1024/                  # Resized 1024px grayscale originals (662 files)
├── dataset/                   # 5-class degraded + good images (3,310 files)
├── labels.csv                 # path, label, level, split, source_id
├── checkpoints/               # Best model weights (M2_best.pt, M3_best.pt)
└── results/
    ├── M2_test_pred.csv       # path, true, pred, prob_good, prob_noise, prob_blur, prob_dark, prob_jpeg
    ├── M3_test_pred.csv
    ├── dl_metrics_summary.csv
    └── figures/               # Training curves, confusion matrices, mild vs strong plots
```

All splits and training steps fix `seed = 42`.

## Quickstart (Google Colab)

1. Open [`notebooks/Part_C_Deep_Learning.ipynb`](notebooks/Part_C_Deep_Learning.ipynb) in Google Colab (GPU runtime recommended).
2. Set `USE_MOCK_DATA = False` to read from Google Drive `/content/drive/MyDrive/cxr` (or `True` to test end-to-end with synthetic `mock_cxr/` data).
3. Run all cells top-to-bottom to train M2 & M3, save checkpoints, export `M2_test_pred.csv` and `M3_test_pred.csv`, and generate Slide Part 4 & 5 figures.

## Quickstart (Local CLI)

```bash
pip install -r requirements.txt

# 1. Generate synthetic mock_cxr/ dataset matching team contract
python scripts/generate_mock.py --output-dir mock_cxr --num-sources 40

# 2. Train & evaluate M2 and M3
python scripts/run_train_eval.py --data-root mock_cxr --models M2 M3 --epochs 15
```

## Repository Structure

- `src/cxr_dl/`: Core Deep Learning package (`config`, `data`, `model`, `engine`, `evaluate`, `visualize`, `mock_data`)
- `notebooks/Part_C_Deep_Learning.ipynb`: Top-to-bottom Colab notebook (ready for Part D integration)
- `scripts/`: CLI entry points for mock data generation and training/evaluation
- `docs/part_c_slide4_notes.md`: Architecture shapes, hyperparameters, and design rationales for Slide Part 4
- `tests/test_contract.py`: Automated contract, shape, CSV schema, and smoke pipeline tests
