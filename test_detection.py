"""
tests/test_detection.py
Unit tests for MetaEnsemble classifier and evaluator.
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.detection.meta_ensemble import MetaEnsemble
from src.detection.evaluator     import MedShieldEvaluator

N_TRAIN, N_TEST, LATENT_DIM, N_CLASSES = 500, 200, 32, 5


def make_latent_data():
    Z_tr = np.random.rand(N_TRAIN, LATENT_DIM).astype(np.float32)
    y_tr = np.random.randint(0, N_CLASSES, N_TRAIN)
    Z_te = np.random.rand(N_TEST,  LATENT_DIM).astype(np.float32)
    y_te = np.random.randint(0, N_CLASSES, N_TEST)
    return Z_tr, y_tr, Z_te, y_te


class TestMetaEnsemble:
    def test_predict_shape(self):
        Z_tr, y_tr, Z_te, _ = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        y_pred = mens.predict(Z_te)
        assert y_pred.shape == (N_TEST,)

    def test_predict_classes_valid(self):
        Z_tr, y_tr, Z_te, _ = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        y_pred = mens.predict(Z_te)
        assert set(y_pred).issubset(set(range(N_CLASSES)))

    def test_proba_shape(self):
        Z_tr, y_tr, Z_te, _ = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        prob = mens.predict_proba(Z_te)
        assert prob.shape == (N_TEST, N_CLASSES)

    def test_proba_sums_to_one(self):
        Z_tr, y_tr, Z_te, _ = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        prob = mens.predict_proba(Z_te)
        np.testing.assert_array_almost_equal(
            prob.sum(axis=1),
            np.ones(N_TEST),
            decimal=5
        )

    def test_evaluate_returns_dict(self):
        Z_tr, y_tr, Z_te, y_te = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        metrics = mens.evaluate(Z_te, y_te)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in metrics

    def test_save_load(self, tmp_path):
        Z_tr, y_tr, Z_te, _ = make_latent_data()
        mens = MetaEnsemble(n_estimators=5, max_depth=5)
        mens.fit(Z_tr, y_tr)
        path = str(tmp_path / "mens.pkl")
        mens.save(path)
        mens2 = MetaEnsemble()
        mens2.load(path)
        np.testing.assert_array_equal(
            mens.predict(Z_te),
            mens2.predict(Z_te)
        )


class TestEvaluator:
    def test_metrics_range(self):
        y_true = np.random.randint(0, N_CLASSES, N_TEST)
        y_pred = np.random.randint(0, N_CLASSES, N_TEST)
        ev = MedShieldEvaluator(output_dir="/tmp/medshield_test/")
        m = ev.evaluate(y_true, y_pred, tag="test")
        assert 0 <= m["accuracy"]  <= 100
        assert 0 <= m["precision"] <= 100
        assert 0 <= m["recall"]    <= 100
        assert 0 <= m["f1"]        <= 100
