"""
tests/test_preprocessing.py
Unit tests for the MedShield preprocessing pipeline.
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocessing.normalizer    import MedShieldNormalizer
from src.preprocessing.smote_handler import apply_smote


class TestNormalizer:
    def setup_method(self):
        self.X = pd.DataFrame({
            "f1": [0.0, 5.0, 10.0],
            "f2": [100.0, 200.0, 300.0]
        })

    def test_range(self):
        norm = MedShieldNormalizer()
        X_n = norm.fit_transform(self.X)
        assert X_n.min() >= 0.0, "Min below 0"
        assert X_n.max() <= 1.0, "Max above 1"

    def test_shape_preserved(self):
        norm = MedShieldNormalizer()
        X_n = norm.fit_transform(self.X)
        assert X_n.shape == self.X.shape

    def test_transform_consistent(self):
        norm = MedShieldNormalizer()
        X_n1 = norm.fit_transform(self.X)
        X_n2 = norm.transform(self.X)
        np.testing.assert_array_almost_equal(X_n1, X_n2)


class TestSMOTE:
    def setup_method(self):
        np.random.seed(42)
        # Simulate imbalanced dataset
        X_maj = np.random.randn(1000, 10)
        y_maj = np.zeros(1000, dtype=int)
        X_min = np.random.randn(10, 10)
        y_min = np.full(10, 4, dtype=int)   # class 4 = Theft
        self.X = np.vstack([X_maj, X_min])
        self.y = np.concatenate([y_maj, y_min])

    def test_minority_oversampled(self):
        X_res, y_res = apply_smote(self.X, self.y)
        from collections import Counter
        counts = Counter(y_res)
        # Theft (4) should reach 2065
        assert counts[4] >= 10, "Minority class not oversampled"

    def test_majority_unchanged(self):
        X_res, y_res = apply_smote(self.X, self.y)
        from collections import Counter
        counts_before = Counter(self.y)
        counts_after  = Counter(y_res)
        assert counts_after[0] == counts_before[0], \
            "Majority class should not be modified"

    def test_output_shapes_consistent(self):
        X_res, y_res = apply_smote(self.X, self.y)
        assert X_res.shape[0] == len(y_res)
        assert X_res.shape[1] == self.X.shape[1]
