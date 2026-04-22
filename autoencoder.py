"""
autoencoder.py
--------------
Second-stage deterministic Autoencoder (AE) in the β-CVAE+AE pipeline.
Receives β-CVAE latent as input and further compresses via feature transfer.
Hyperparams: layers 64→32, batch=64, lr=0.001, activation=ELU, L1=1e-5
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import logging

logger = logging.getLogger(__name__)


class AutoEncoder:
    """
    Lightweight deterministic AE — second stage of the DAE pipeline.
    Input: intermediate latent from β-CVAE (dim = cvae_latent_dim)
    Output: refined latent z (dim = latent_dim)
    """

    def __init__(self, input_dim: int,
                 hidden_dims: list = [64, 32],
                 latent_dim: int = 32,
                 lr: float = 0.001,
                 activation: str = "elu",
                 l1_reg: float = 1e-5):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.lr = lr
        self.activation = activation
        self.l1_reg = l1_reg
        self.encoder, self.decoder, self.model = self._build()

    def _build(self):
        reg = keras.regularizers.L1(self.l1_reg)

        # ── Encoder ────────────────────────────────────────────────
        enc_in = keras.Input(shape=(self.input_dim,))
        h = enc_in
        for units in self.hidden_dims[:-1]:
            h = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(h)
        z = layers.Dense(self.latent_dim, activation=self.activation,
                         name="latent_z", kernel_regularizer=reg)(h)
        encoder = keras.Model(enc_in, z, name="ae_encoder")

        # ── Decoder ────────────────────────────────────────────────
        dec_in = keras.Input(shape=(self.latent_dim,))
        h = dec_in
        for units in reversed(self.hidden_dims[:-1]):
            h = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(h)
        x_recon = layers.Dense(self.input_dim,
                               activation="sigmoid")(h)
        decoder = keras.Model(dec_in, x_recon, name="ae_decoder")

        # ── Full AE ────────────────────────────────────────────────
        ae_in = keras.Input(shape=(self.input_dim,))
        z_out = encoder(ae_in)
        recon = decoder(z_out)
        model = keras.Model(ae_in, recon, name="autoencoder")
        model.compile(
            optimizer=keras.optimizers.Nadam(self.lr),
            loss="mse"
        )
        return encoder, decoder, model

    def fit(self, Z_train: np.ndarray, Z_val: np.ndarray,
            epochs: int = 20, batch_size: int = 64):
        logger.info(
            f"Training AE (stage 2) | "
            f"input_dim={self.input_dim} | latent_dim={self.latent_dim}"
        )
        return self.model.fit(
            Z_train, Z_train,
            validation_data=(Z_val, Z_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

    def encode(self, Z: np.ndarray) -> np.ndarray:
        """Compress β-CVAE latent → refined z."""
        return self.encoder.predict(Z, verbose=0)

    def save(self, path: str = "outputs/models/autoencoder/") -> None:
        os.makedirs(path, exist_ok=True)
        self.encoder.save(os.path.join(path, "encoder.h5"))
        self.decoder.save(os.path.join(path, "decoder.h5"))
        logger.info(f"AE saved to {path}")

    def load(self, path: str = "outputs/models/autoencoder/") -> None:
        self.encoder = keras.models.load_model(
            os.path.join(path, "encoder.h5"))
        self.decoder = keras.models.load_model(
            os.path.join(path, "decoder.h5"))
        logger.info(f"AE loaded from {path}")
