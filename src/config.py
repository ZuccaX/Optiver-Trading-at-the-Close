"""Shared configuration for the Optiver closing auction experiments."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
XGB_DATA_DIR = PROCESSED_DATA_DIR / "XGBoost"
DL_DATA_DIR = PROCESSED_DATA_DIR / "GRU_Transformer"

TARGET_COL = "target"
ROW_ID_COL = "row_id"
SEQ_LEN = 6
RANDOM_STATE = 42

XGB_FEATURES = [
    "stock_id",
    "date_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
    "is_price_missing",
    "imb_ratio",
    "price_diff",
    "volume_imb",
    "near_far_diff",
]

DL_FEATURES = [
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
    "is_price_missing",
    "imb_ratio",
    "price_diff",
    "volume_imb",
    "near_far_diff",
]
