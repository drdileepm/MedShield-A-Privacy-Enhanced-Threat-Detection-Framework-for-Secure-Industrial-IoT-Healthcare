"""
dae_pipeline.py
---------------
Full two-level DAE pipeline: β-CVAE → AE → z
This is the primary MedShield encoding variant (β-CVAE+AE).
Transforms raw input x into privacy-preserving latent vector z.
"""

import numpy as np
from tensorflow.keras.utils import to_categorical
from src.encoding.beta_cvae import BetaCVAE
from src.encoding.autoencoder import AutoEncoder
import logging
import os

logger = logging.getLogger(__name__)


class DAEPipeline:
    """
    Full MedShield privacy-preserving encoding pipeline.

    Stage 1: β-CVAE  → intermediate latent z1 (class-conditioned)
    Stage 2: AE      → refined latent z  (further compressed)

    Only z is shared with TCA and used by MEns for classification.
    Raw data x is never transmitted.
    """

    def __init__(self, input_dim: int, n_classes: int = 5,
                 cvae_hidden: list = [64, 32], cvae_latent: int = 32,
                 ae_hidden: list = [64, 32], ae_latent: int = 32,
                 beta: float = 0.01, lr: float = 0.001,
                 activation: str = "elu", l1_reg: float = 1e-5):
        self.n_classes = n_classes
        self.cvae = BetaCVAE(
            input_dim=input_dim,
            n_classes=n_classes,
            hidden_dims=cvae_hidden,
            latent_dim=cvae_latent,
            beta=beta,
            lr=lr,
            activation=activation,
            l1_reg=l1_reg
        )
        self.ae = AutoEncoder(
            input_dim=cvae_latent,
            hidden_dims=ae_hidden,
            latent_dim=ae_latent,
            lr=lr,
            activation=activation,
            l1_reg=l1_reg
        )
        self._fitted = False

    def _to_onehot(self, y: np.ndarray) -> np.ndarray:
        return to_categorical(y, num_classes=self.n_classes)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray,
            epochs: int = 20, batch_size: int = 64) -> None:
        """Train β-CVAE then AE sequentially."""

        y_train_oh = self._to_onehot(y_train)
        y_val_oh   = self._to_onehot(y_val)

        # Stage 1: β-CVAE
        logger.info("=== Stage 1: Training β-CVAE ===")
        self.cvae.fit(X_train, y_train_oh,
                      X_val, y_val_oh,
                      epochs=epochs, batch_size=batch_size)

        # Get intermediate latents for stage 2
        Z1_train = self.cvae.encode(X_train, y_train_oh)
        Z1_val   = self.cvae.encode(X_val, y_val_oh)

        # Stage 2: AE
        logger.info("=== Stage 2: Training AE (feature transfer) ===")
        self.ae.fit(Z1_train, Z1_val,
                    epochs=epochs, batch_size=batch_size)

        self._fitted = True
        logger.info("DAE pipeline training complete.")

    def encode(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Transform raw data x → privacy-preserving latent z.
        z is the sole output shared with TCA and fed to MEns.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before encode().")
        y_oh = self._to_onehot(y)
        z1 = self.cvae.encode(X, y_oh)
        z  = self.ae.encode(z1)
        return z

    def save(self, base_path: str = "outputs/models/dae/") -> None:
        self.cvae.save(os.path.join(base_path, "beta_cvae/"))
        self.ae.save(os.path.join(base_path, "autoencoder/"))
        logger.info(f"DAE pipeline saved to {base_path}")

    def load(self, base_path: str = "outputs/models/dae/") -> None:
        self.cvae.load(os.path.join(base_path, "beta_cvae/"))
        self.ae.load(os.path.join(base_path, "autoencoder/"))
        self._fitted = True
        logger.info(f"DAE pipeline loaded from {base_path}")
