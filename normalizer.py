"""
normalizer.py
-------------
Min-max normalisation: F_norm = (F - F_min) / (F_max - F_min)
Rescales all features to [0, 1] before DAE and MEns input.
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class MedShieldNormalizer:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        logger.info("Fitting and transforming with min-max normaliser.")
        return self.scaler.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X)

    def save(self, path: str = "outputs/models/scaler.pkl") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.scaler, path)
        logger.info(f"Scaler saved to {path}")

    def load(self, path: str = "outputs/models/scaler.pkl") -> None:
        self.scaler = joblib.load(path)
        logger.info(f"Scaler loaded from {path}")
