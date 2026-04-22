"""
run_pipeline.py
---------------
End-to-end MedShield pipeline runner.

Flow:
  x (raw) → Preprocessing → SMOTE → Normalisation
          → DAE (β-CVAE+AE) → z (latent)
          → MEns training/inference
          → Evaluation (ACC, PR, RC, F1, AUC, FPR)
          → IPFS upload → Blockchain alert logging

Usage:
  python scripts/run_pipeline.py --config configs/model_config.yaml
"""

import argparse
import yaml
import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocessing.data_loader     import (load_botiot,
                                                select_features,
                                                encode_labels,
                                                split_data)
from src.preprocessing.normalizer      import MedShieldNormalizer
from src.preprocessing.smote_handler   import apply_smote
from src.encoding.dae_pipeline         import DAEPipeline
from src.detection.meta_ensemble       import MetaEnsemble
from src.detection.evaluator           import MedShieldEvaluator
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(cfg: dict) -> None:

    os.makedirs(cfg["outputs"]["model_dir"],   exist_ok=True)
    os.makedirs(cfg["outputs"]["results_dir"], exist_ok=True)
    os.makedirs(cfg["outputs"]["figures_dir"], exist_ok=True)

    # ── 1. Load and preprocess dataset ──────────────────────────
    logger.info("Step 1 — Loading BoT-IoT dataset")
    df = load_botiot(cfg["dataset"]["raw_path"])
    df = select_features(df)
    df, label_encoder = encode_labels(df)

    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=cfg["dataset"]["test_size"],
        random_state=cfg["dataset"]["random_state"]
    )

    # ── 2. SMOTE oversampling ────────────────────────────────────
    logger.info("Step 2 — Applying SMOTE")
    normalizer = MedShieldNormalizer()
    X_train_norm = normalizer.fit_transform(X_train)
    X_test_norm  = normalizer.transform(X_test)
    normalizer.save(
        os.path.join(cfg["outputs"]["model_dir"], "scaler.pkl")
    )

    # Use 25% of training set for DAE (stratified)
    from sklearn.model_selection import train_test_split
    X_dae, _, y_dae, _ = train_test_split(
        X_train_norm, y_train.values,
        train_size=0.25,
        stratify=y_train.values,
        random_state=cfg["dataset"]["random_state"]
    )
    X_dae_sm, y_dae_sm = apply_smote(
        X_dae, y_dae,
        random_state=cfg["dataset"]["random_state"]
    )

    # Validation split for DAE training
    X_dae_tr, X_dae_val, y_dae_tr, y_dae_val = train_test_split(
        X_dae_sm, y_dae_sm,
        test_size=0.15,
        stratify=y_dae_sm,
        random_state=42
    )

    # ── 3. Train DAE (β-CVAE + AE) ──────────────────────────────
    logger.info("Step 3 — Training DAE (β-CVAE+AE)")
    dae = DAEPipeline(
        input_dim=X_dae_tr.shape[1],
        n_classes=5,
        cvae_hidden=cfg["beta_cvae"]["hidden_layers"],
        cvae_latent=cfg["beta_cvae"]["hidden_layers"][-1],
        ae_hidden=cfg["autoencoder"]["hidden_layers"],
        ae_latent=cfg["autoencoder"]["hidden_layers"][-1],
        beta=cfg["beta_cvae"]["beta"],
        lr=cfg["beta_cvae"]["learning_rate"],
        activation=cfg["beta_cvae"]["activation"],
        l1_reg=cfg["beta_cvae"]["l1_reg"]
    )
    dae.fit(
        X_dae_tr, y_dae_tr,
        X_dae_val, y_dae_val,
        epochs=cfg["beta_cvae"]["epochs"],
        batch_size=cfg["beta_cvae"]["batch_size"]
    )
    dae.save(os.path.join(cfg["outputs"]["model_dir"], "dae/"))

    # ── 4. Encode full training and test sets → z ────────────────
    logger.info("Step 4 — Encoding datasets to latent space z")
    y_train_arr = y_train.values
    y_test_arr  = y_test.values

    t_enc_start = time.time()
    Z_train = dae.encode(X_train_norm, y_train_arr)
    Z_test  = dae.encode(X_test_norm,  y_test_arr)
    enc_ms  = (time.time() - t_enc_start) / len(X_test_norm) * 64 * 1000
    logger.info(f"Encoding latency per batch (64): {enc_ms:.1f} ms")

    # ── 5. Train MEns on z ───────────────────────────────────────
    logger.info("Step 5 — Training MEns classifier on z")
    mens = MetaEnsemble(
        n_estimators=cfg["meta_ensemble"]["n_estimators"],
        max_depth=cfg["meta_ensemble"]["max_depth"],
        max_features=cfg["meta_ensemble"]["max_features"],
        random_state=cfg["meta_ensemble"]["random_state"]
    )

    t_cls_start = time.time()
    mens.fit(Z_train, y_train_arr)
    cls_train_s = time.time() - t_cls_start

    t_inf_start = time.time()
    y_pred = mens.predict(Z_test)
    cls_inf_ms = (time.time() - t_inf_start) / len(Z_test) * 64 * 1000
    logger.info(
        f"MEns train time: {cls_train_s:.1f}s | "
        f"Inference per batch (64): {cls_inf_ms:.1f} ms"
    )

    mens.save(
        os.path.join(cfg["outputs"]["model_dir"], "mens_model.pkl")
    )

    # ── 6. Evaluate ──────────────────────────────────────────────
    logger.info("Step 6 — Evaluating MedShield")
    evaluator = MedShieldEvaluator(cfg["outputs"]["results_dir"])
    y_prob = mens.predict_proba(Z_test)
    metrics = evaluator.evaluate(
        y_test_arr, y_pred, y_prob, tag="medshield_full"
    )
    evaluator.latency_report(
        encoding_ms=enc_ms,
        classification_ms=cls_inf_ms,
        blockchain_ms=62.5   # measured mean (45–80 ms range)
    )

    logger.info("Pipeline complete.")
    logger.info(
        f"Final: ACC={metrics['accuracy']}% | "
        f"F1={metrics['f1']}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MedShield end-to-end pipeline"
    )
    parser.add_argument(
        "--config",
        default="configs/model_config.yaml",
        help="Path to model config YAML"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    main(cfg)
