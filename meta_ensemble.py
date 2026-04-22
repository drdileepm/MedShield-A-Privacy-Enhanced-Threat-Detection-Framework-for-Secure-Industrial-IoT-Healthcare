"""
meta_ensemble.py
----------------
Meta-Ensemble (MEns) classifier — bagging-based Random Forest.
Trained and inferred directly on latent representations z.
Config: n_estimators=47, max_depth=37, max_features=0.5
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             roc_auc_score, classification_report)
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = ["DDoS", "DoS", "Normal", "Reconnaissance", "Theft"]


class MetaEnsemble:
    """
    MEns — Random Forest ensemble classifier for IIoT intrusion detection.
    Operates exclusively on privacy-preserving latent vectors z.

    Majority vote across n_estimators Decision Trees.
    Final prediction: P = argmax_C sum_i I{DT_i(z) = C}
    """

    def __init__(self, n_estimators: int = 47,
                 max_depth: int = 37,
                 max_features: float = 0.5,
                 random_state: int = 42,
                 n_jobs: int = -1):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
            bootstrap=True
        )
        self.n_estimators = n_estimators

    def fit(self, Z_train: np.ndarray,
            y_train: np.ndarray) -> "MetaEnsemble":
        logger.info(
            f"Training MEns | n_estimators={self.n_estimators} | "
            f"input_dim={Z_train.shape[1]}"
        )
        self.clf.fit(Z_train, y_train)
        logger.info("MEns training complete.")
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return self.clf.predict(Z)

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(Z)

    def evaluate(self, Z_test: np.ndarray,
                 y_test: np.ndarray) -> dict:
        """Compute ACC, PR, RC, F1, AUC, FPR — class-wise and macro."""
        y_pred = self.predict(Z_test)
        y_prob = self.predict_proba(Z_test)

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred,
                                         average="macro",
                                         zero_division=0),
            "recall":    recall_score(y_test, y_pred,
                                      average="macro",
                                      zero_division=0),
            "f1":        f1_score(y_test, y_pred,
                                  average="macro",
                                  zero_division=0),
        }

        try:
            metrics["roc_auc"] = roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="macro"
            )
        except Exception:
            metrics["roc_auc"] = None

        # Class-wise report
        report = classification_report(
            y_test, y_pred,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True
        )
        metrics["class_report"] = report

        logger.info(
            f"ACC={metrics['accuracy']:.4f} | "
            f"PR={metrics['precision']:.4f} | "
            f"RC={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f}"
        )
        print(classification_report(
            y_test, y_pred,
            target_names=CLASS_NAMES,
            zero_division=0
        ))
        return metrics

    def save(self, path: str = "outputs/models/mens_model.pkl") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.clf, path)
        logger.info(f"MEns saved to {path}")

    def load(self, path: str = "outputs/models/mens_model.pkl") -> None:
        self.clf = joblib.load(path)
        logger.info(f"MEns loaded from {path}")
