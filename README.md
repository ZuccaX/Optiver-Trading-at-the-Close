# Optiver Trading at the Close: Price Movement Prediction

This project builds machine learning and deep learning models for short-term stock price movement prediction using the Optiver closing auction dataset. It compares a tabular XGBoost baseline with sequential GRU and Transformer models, then combines them with a late-fusion ensemble.

## Highlights

- Engineered tabular and sequential features from auction order-book signals.
- Used a strict time-based train / validation / test split to reduce leakage.
- Compared XGBoost, stacked GRU, and Time-Series Transformer models.
- Aligned model predictions by row ID for weighted late fusion.
- Evaluated models with MAE, RMSE, and R2 on the held-out test set.

## Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| XGBoost | 5.87348 | 8.80134 | 0.01703 |
| GRU | 5.80721 | 8.68048 | 0.02462 |
| Transformer | 5.81066 | 8.68587 | 0.02341 |
| GRU + Transformer (0.5 / 0.5) | 5.80361 | 8.67655 | 0.02550 |
| Ensemble, equal weight | 5.80136 | 8.67631 | 0.02556 |
| Ensemble, weighted (0.2 / 0.3 / 0.5) | **5.80127** | **8.67533** | **0.02578** |

The best test-set performance came from the weighted late-fusion ensemble.

## Method

```mermaid
graph TD
    A[Raw Optiver auction data] --> B[Cleaning and feature engineering]
    B --> C1[2D tabular features]
    B --> C2[3D sliding-window tensors]
    C1 --> D1[XGBoost]
    C2 --> D2[Stacked GRU]
    C2 --> D3[Time-Series Transformer]
    D1 --> E[Prediction alignment by row_id]
    D2 --> E
    D3 --> E
    E --> F[Late-fusion ensemble]
    F --> G[MAE, RMSE, R2 evaluation]
```

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── data/
│   └── README.md                 # Dataset source and expected local layout
├── docs/
│   └── project_structure.md      # Notes on the cleaned GitHub structure
├── notebooks/
│   ├── 01_data_preparation.ipynb # Feature engineering and train/val/test files
│   └── 02_model_experiments.ipynb# XGBoost, GRU, Transformer, and ensemble runs
├── reports/
│   ├── final_results.md          # Model comparison and final metrics
│   └── figures/                  # Optional generated plots
├── src/
│   └── optiver_close/
│       ├── config.py             # Shared paths, feature lists, and constants
│       ├── data.py               # Loaders for prepared CSV and NPZ splits
│       ├── ensemble.py           # Weighted late-fusion utilities
│       ├── metrics.py            # Regression evaluation helpers
│       └── models.py             # PyTorch GRU and Transformer definitions
└── tests/
    └── test_ensemble.py          # Lightweight tests for ensemble utilities
```

The repository is organized as a cleaned GitHub showcase version of the original coursework project. The notebooks preserve the original experiment workflow, while `src/optiver_close/` exposes reusable pieces of the implementation for easier review.

## Setup

Create a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

The dataset is not included in this repository. Download it from the Kaggle competition page:

https://www.kaggle.com/competitions/optiver-trading-at-the-close

Expected local data layout:

```text
data/
├── raw/
│   └── train.csv
└── processed/
    ├── XGBoost/
    │   ├── xgb_train.csv
    │   ├── xgb_val.csv
    │   └── xgb_test.csv
    └── GRU_Transformer/
        ├── dl_train.npz
        ├── dl_val.npz
        └── dl_test.npz
```

Large data files, model checkpoints, and generated outputs are excluded by `.gitignore`.

## Usage

Run the notebooks in order:

1. `notebooks/01_data_preparation.ipynb`
2. `notebooks/02_model_experiments.ipynb`

The reusable Python modules under `src/optiver_close/` contain the core model definitions, metrics, data loaders, and ensemble helpers used by the notebook workflow.

To run the lightweight test suite:

```bash
pytest
```

## License

The code in this repository is licensed under the Apache License 2.0. The dataset is provided by Kaggle and Optiver and is subject to the original competition terms.
