"""
smote_handler.py
----------------
Applies SMOTE to address class imbalance in the BoT-IoT training set.
Normal class oversampled to 5,300; Theft class to 2,065.
Majority classes (DDoS, DoS, Recon) left unchanged.
"""

import numpy as np
from imblearn.over_sampling import SMOTE
from collections import Counter
import logging

logger = logging.getLogger(__name__)

CLASS_MAP = {
    0: "DDoS",
    1: "DoS",
    2: "Normal",
    3: "Reconnaissance",
    4: "Theft"
}

SMOTE_STRATEGY = {
    2: 5300,   # Normal
    4: 2065    # Theft
}


def apply_smote(X: np.ndarray, y: np.ndarray,
                random_state: int = 42) -> tuple:
    """
    Apply SMOTE only to under-represented classes.
    Returns resampled X, y arrays.
    """
    logger.info(f"Class distribution before SMOTE: {Counter(y)}")

    strategy = {
        cls: count for cls, count in SMOTE_STRATEGY.items()
        if cls in Counter(y) and Counter(y)[cls] < count
    }

    if not strategy:
        logger.info("No SMOTE needed — all target classes already sufficient.")
        return X, y

    sm = SMOTE(sampling_strategy=strategy,
               random_state=random_state, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X, y)

    logger.info(f"Class distribution after SMOTE:  {Counter(y_res)}")
    return X_res, y_res
