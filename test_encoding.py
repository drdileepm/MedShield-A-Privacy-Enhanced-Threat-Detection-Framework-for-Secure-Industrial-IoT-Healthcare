"""
tests/test_encoding.py
Unit tests for β-VAE, β-CVAE, AE, and full DAE pipeline.
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.encoding.beta_vae    import BetaVAE
from src.encoding.autoencoder import AutoEncoder
from src.encoding.dae_pipeline import DAEPipeline

N, D, N_CLASSES = 200, 10, 5


def make_data():
    X = np.random.rand(N, D).astype(np.float32)
    y = np.random.randint(0, N_CLASSES, N)
    return X, y


class TestBetaVAE:
    def test_latent_shape(self):
        X, _ = make_data()
        vae = BetaVAE(input_dim=D, hidden_dims=[16, 8],
                      latent_dim=8, beta=0.0001)
        vae.fit(X[:160], X[160:], epochs=2, batch_size=32)
        z = vae.encode(X)
        assert z.shape == (N, 8), f"Expected ({N},8), got {z.shape}"

    def test_mean_shape(self):
        X, _ = make_data()
        vae = BetaVAE(input_dim=D, hidden_dims=[16, 8],
                      latent_dim=8)
        vae.fit(X[:160], X[160:], epochs=1, batch_size=32)
        mu = vae.encode_mean(X)
        assert mu.shape == (N, 8)


class TestAutoEncoder:
    def test_encode_shape(self):
        Z_in = np.random.rand(N, 8).astype(np.float32)
        ae = AutoEncoder(input_dim=8, hidden_dims=[8, 4],
                         latent_dim=4)
        ae.fit(Z_in[:160], Z_in[160:], epochs=2, batch_size=32)
        z = ae.encode(Z_in)
        assert z.shape == (N, 4)


class TestDAEPipeline:
    def test_full_pipeline_shape(self):
        X, y = make_data()
        dae = DAEPipeline(
            input_dim=D, n_classes=N_CLASSES,
            cvae_hidden=[16, 8], cvae_latent=8,
            ae_hidden=[8, 4], ae_latent=4,
            beta=0.01
        )
        X_tr, y_tr = X[:160], y[:160]
        X_val, y_val = X[160:], y[160:]
        dae.fit(X_tr, y_tr, X_val, y_val, epochs=2, batch_size=32)
        z = dae.encode(X, y)
        assert z.shape == (N, 4), \
            f"Expected ({N},4), got {z.shape}"

    def test_encode_before_fit_raises(self):
        X, y = make_data()
        dae = DAEPipeline(input_dim=D, n_classes=N_CLASSES)
        with pytest.raises(RuntimeError):
            dae.encode(X, y)
