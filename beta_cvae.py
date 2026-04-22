"""
beta_cvae.py
------------
β-CVAE: class-conditioned VAE (first stage of two-level DAE pipeline).
Conditions encoder and decoder on class label y.
Hyperparams: β=0.01, layers 64→32, batch=64, lr=0.001, activation=ELU
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import logging

logger = logging.getLogger(__name__)


class Sampling(layers.Layer):
    def call(self, inputs):
        mu, log_var = inputs
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * log_var) * eps


class BetaCVAE:
    """
    β-Conditional VAE for class-aware latent representation learning.

    Parameters
    ----------
    input_dim   : int   — number of input features
    n_classes   : int   — number of attack categories (5 for BoT-IoT)
    hidden_dims : list  — hidden layer sizes, e.g. [64, 32]
    latent_dim  : int   — dimensionality of z
    beta        : float — KL weighting scalar (0.01)
    lr          : float — learning rate
    l1_reg      : float — L1 regularisation coefficient
    """

    def __init__(self, input_dim: int, n_classes: int = 5,
                 hidden_dims: list = [64, 32], latent_dim: int = 32,
                 beta: float = 0.01, lr: float = 0.001,
                 activation: str = "elu", l1_reg: float = 1e-5):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.beta = beta
        self.lr = lr
        self.activation = activation
        self.l1_reg = l1_reg
        self.encoder, self.decoder, self.model = self._build()

    def _build(self):
        reg = keras.regularizers.L1(self.l1_reg)

        # ── Encoder ────────────────────────────────────────────────
        x_input = keras.Input(shape=(self.input_dim,), name="x_input")
        y_input = keras.Input(shape=(self.n_classes,), name="y_input")
        xy = layers.Concatenate()([x_input, y_input])

        h = xy
        for units in self.hidden_dims:
            h = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(h)

        mu      = layers.Dense(self.latent_dim, name="mu")(h)
        log_var = layers.Dense(self.latent_dim, name="log_var")(h)
        z       = Sampling(name="z")([mu, log_var])
        encoder = keras.Model([x_input, y_input],
                              [mu, log_var, z], name="cvae_encoder")

        # ── Decoder ────────────────────────────────────────────────
        z_input  = keras.Input(shape=(self.latent_dim,), name="z_input")
        y_input2 = keras.Input(shape=(self.n_classes,), name="y_input2")
        zy = layers.Concatenate()([z_input, y_input2])

        h = zy
        for units in reversed(self.hidden_dims):
            h = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(h)

        x_recon = layers.Dense(self.input_dim,
                               activation="sigmoid",
                               name="reconstruction")(h)
        decoder = keras.Model([z_input, y_input2],
                              x_recon, name="cvae_decoder")

        # ── Full CVAE ──────────────────────────────────────────────
        x_in = keras.Input(shape=(self.input_dim,))
        y_in = keras.Input(shape=(self.n_classes,))
        mu_out, log_var_out, z_out = encoder([x_in, y_in])
        x_reconstructed = decoder([z_out, y_in])
        model = keras.Model([x_in, y_in], x_reconstructed,
                            name="beta_cvae")

        recon_loss = tf.reduce_mean(
            keras.losses.mse(x_in, x_reconstructed)
        ) * self.input_dim
        kl_loss = -0.5 * tf.reduce_mean(
            1 + log_var_out - tf.square(mu_out) - tf.exp(log_var_out)
        )
        model.add_loss(recon_loss + self.beta * kl_loss)
        model.compile(optimizer=keras.optimizers.Nadam(self.lr))
        return encoder, decoder, model

    def fit(self, X_train: np.ndarray, y_onehot_train: np.ndarray,
            X_val: np.ndarray, y_onehot_val: np.ndarray,
            epochs: int = 20, batch_size: int = 64):
        logger.info(
            f"Training β-CVAE | β={self.beta} | "
            f"latent_dim={self.latent_dim} | epochs={epochs}"
        )
        return self.model.fit(
            [X_train, y_onehot_train], X_train,
            validation_data=([X_val, y_onehot_val], X_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

    def encode(self, X: np.ndarray,
               y_onehot: np.ndarray) -> np.ndarray:
        """Return sampled latent z conditioned on class label."""
        _, _, z = self.encoder.predict([X, y_onehot], verbose=0)
        return z

    def save(self, path: str = "outputs/models/beta_cvae/") -> None:
        os.makedirs(path, exist_ok=True)
        self.encoder.save(os.path.join(path, "encoder.h5"))
        self.decoder.save(os.path.join(path, "decoder.h5"))
        logger.info(f"β-CVAE saved to {path}")

    def load(self, path: str = "outputs/models/beta_cvae/") -> None:
        self.encoder = keras.models.load_model(
            os.path.join(path, "encoder.h5"),
            custom_objects={"Sampling": Sampling}
        )
        self.decoder = keras.models.load_model(
            os.path.join(path, "decoder.h5")
        )
        logger.info(f"β-CVAE loaded from {path}")
