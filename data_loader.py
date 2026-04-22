"""
data_loader.py
--------------
Loads and merges BoT-IoT CSV files, applies label encoding,
and splits into train/test partitions.
"""

import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SELECTED_FEATURES = [
    "pkSeqID", "proto", "saddr", "sport",
    "daddr", "dport", "seq", "stddev",
    "N_IN_Conn_P_SrcIP", "min"
]

LABEL_COLUMN = "attack"
CATEGORY_COLUMN = "category"


def load_botiot(raw_dir: str) -> pd.DataFrame:
    """Load and concatenate all BoT-IoT CSV partitions."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. "
            "Download the BoT-IoT dataset from: "
            "https://research.unsw.edu.au/projects/bot-iot-dataset"
        )
    logger.info(f"Loading {len(files)} CSV file(s) from {raw_dir}")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files],
                   ignore_index=True)
    logger.info(f"Total records loaded: {len(df):,}")
    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the 10 features used in MedShield."""
    available = [c for c in SELECTED_FEATURES if c in df.columns]
    missing = set(SELECTED_FEATURES) - set(available)
    if missing:
        logger.warning(f"Missing features (will be skipped): {missing}")
    return df[available + [CATEGORY_COLUMN]].copy()


def encode_labels(df: pd.DataFrame) -> tuple:
    """Encode attack category labels to integers."""
    le = LabelEncoder()
    df["label"] = le.fit_transform(df[CATEGORY_COLUMN].fillna("Normal"))
    logger.info(f"Classes: {dict(enumerate(le.classes_))}")
    return df, le


def split_data(df: pd.DataFrame, test_size: float = 0.25,
               random_state: int = 42) -> tuple:
    """Stratified train/test split."""
    X = df.drop(columns=[CATEGORY_COLUMN, "label"])
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        stratify=y, random_state=random_state
    )
    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


def save_splits(X_train, X_test, y_train, y_test,
                out_dir: str = "data/processed/") -> None:
    os.makedirs(out_dir, exist_ok=True)
    X_train.to_csv(os.path.join(out_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(out_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(out_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(out_dir, "y_test.csv"), index=False)
    logger.info(f"Splits saved to {out_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/")
    parser.add_argument("--output", default="data/processed/")
    args = parser.parse_args()

    df = load_botiot(args.input)
    df = select_features(df)
    df, le = encode_labels(df)
    X_train, X_test, y_train, y_test = split_data(df)
    save_splits(X_train, X_test, y_train, y_test, args.output)
