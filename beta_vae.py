"""
beta_vae.py
-----------
β-VAE: single-level privacy-preserving encoder.
Loss: L = L_Recon + β * L_KL
Hyperparams: β=0.0001, layers 50→25, batch=50, lr=0.005, activation=ELU
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import logging

logger = logging.getLogger(__name__)


class Sampling(layers.Layer):
    """Reparameterisation trick: z = mu + eps * sigma."""
    def call(self, inputs):
        mu, log_var = inputs
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * log_var) * eps


class BetaVAE:
    """
    β-VAE for single-level privacy-preserving feature encoding.

    Parameters
    ----------
    input_dim   : int   — number of input features (d)
    hidden_dims : list  — encoder hidden layer sizes, e.g. [50, 25]
    latent_dim  : int   — dimensionality of z
    beta        : float — KL weighting scalar (0.0001 for BoT-IoT)
    lr          : float — learning rate
    activation  : str   — hidden layer activation function
    l1_reg      : float — L1 regularisation coefficient
    """

    def __init__(self, input_dim: int, hidden_dims: list = [50, 25],
                 latent_dim: int = 25, beta: float = 0.0001,
                 lr: float = 0.005, activation: str = "elu",
                 l1_reg: float = 1e-7):
        self.input_dim = input_dim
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
        enc_input = keras.Input(shape=(self.input_dim,), name="enc_input")
        x = enc_input
        for units in self.hidden_dims[:-1]:
            x = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(x)
        x = layers.Dense(self.hidden_dims[-1],
                         activation=self.activation,
                         kernel_regularizer=reg)(x)
        mu      = layers.Dense(self.latent_dim, name="mu")(x)
        log_var = layers.Dense(self.latent_dim, name="log_var")(x)
        z       = Sampling(name="z")([mu, log_var])
        encoder = keras.Model(enc_input, [mu, log_var, z], name="encoder")

        # ── Decoder ────────────────────────────────────────────────
        dec_input = keras.Input(shape=(self.latent_dim,), name="dec_input")
        x = dec_input
        for units in reversed(self.hidden_dims):
            x = layers.Dense(units, activation=self.activation,
                             kernel_regularizer=reg)(x)
        dec_output = layers.Dense(self.input_dim,
                                  activation="sigmoid",
                                  name="reconstruction")(x)
        decoder = keras.Model(dec_input, dec_output, name="decoder")

        # ── Full VAE ───────────────────────────────────────────────
        vae_input = keras.Input(shape=(self.input_dim,))
        mu_out, log_var_out, z_out = encoder(vae_input)
        reconstruction = decoder(z_out)
        model = keras.Model(vae_input, reconstruction, name="beta_vae")

        # ── Loss ───────────────────────────────────────────────────
        recon_loss = tf.reduce_mean(
            keras.losses.mse(vae_input, reconstruction)
        ) * self.input_dim
        kl_loss = -0.5 * tf.reduce_mean(
            1 + log_var_out - tf.square(mu_out) - tf.exp(log_var_out)
        )
        model.add_loss(recon_loss + self.beta * kl_loss)
        model.compile(optimizer=keras.optimizers.Nadam(self.lr))
        return encoder, decoder, model

    def fit(self, X_train: np.ndarray, X_val: np.ndarray,
            epochs: int = 20, batch_size: int = 50) -> keras.callbacks.History:
        logger.info(
            f"Training β-VAE | β={self.beta} | "
            f"latent_dim={self.latent_dim} | epochs={epochs}"
        )
        return self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Return latent vector z (sampled from posterior)."""
        _, _, z = self.encoder.predict(X, verbose=0)
        return z

    def encode_mean(self, X: np.ndarray) -> np.ndarray:
        """Return posterior mean mu (deterministic encoding)."""
        mu, _, _ = self.encoder.predict(X, verbose=0)
        return mu

    def save(self, path: str = "outputs/models/beta_vae/") -> None:
        os.makedirs(path, exist_ok=True)
        self.encoder.save(os.path.join(path, "encoder.h5"))
        self.decoder.save(os.path.join(path, "decoder.h5"))
        logger.info(f"β-VAE saved to {path}")

    def load(self, path: str = "outputs/models/beta_vae/") -> None:
        self.encoder = keras.models.load_model(
            os.path.join(path, "encoder.h5"),
            custom_objects={"Sampling": Sampling}
        )
        self.decoder = keras.models.load_model(
            os.path.join(path, "decoder.h5")
        )
        logger.info(f"β-VAE loaded from {path}")
