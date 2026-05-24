# Data

This repository does not include the raw or processed Optiver data files because they are large and are governed by the original Kaggle competition terms.

Download the dataset from Kaggle:

- Competition: Optiver - Trading at the Close
- URL: https://www.kaggle.com/competitions/optiver-trading-at-the-close

Expected local layout for the notebooks:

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

The `.gitignore` intentionally excludes these files from version control.
