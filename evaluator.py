"""
evaluator.py
------------
Comprehensive evaluation: ACC, PR, RC, F1, AUC, FPR.
Class-wise and macro-averaged metrics for BoT-IoT attack categories.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = ["DDoS", "DoS", "Normal", "Reconnaissance", "Theft"]


class MedShieldEvaluator:

    def __init__(self, output_dir: str = "outputs/results/"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def evaluate(self, y_true: np.ndarray,
                 y_pred: np.ndarray,
                 y_prob: np.ndarray = None,
                 tag: str = "medshield") -> dict:

        metrics = {
            "accuracy":  round(accuracy_score(y_true, y_pred) * 100, 2),
            "precision": round(precision_score(
                y_true, y_pred, average="macro",
                zero_division=0) * 100, 2),
            "recall":    round(recall_score(
                y_true, y_pred, average="macro",
                zero_division=0) * 100, 2),
            "f1":        round(f1_score(
                y_true, y_pred, average="macro",
                zero_division=0) * 100, 2),
        }

        # False Positive Rate (macro)
        cm = confusion_matrix(y_true, y_pred)
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=1) +
                         cm.sum(axis=0) - np.diag(cm))
        fpr_per_class = fp / (fp + tn + 1e-9)
        metrics["fpr_macro"] = round(fpr_per_class.mean() * 100, 2)

        if y_prob is not None:
            try:
                metrics["roc_auc"] = round(roc_auc_score(
                    y_true, y_prob,
                    multi_class="ovr", average="macro"
                ) * 100, 2)
            except Exception:
                metrics["roc_auc"] = None

        # Class-wise report
        report = classification_report(
            y_true, y_pred,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True
        )
        metrics["class_report"] = report

        # Print summary
        print(f"\n{'='*50}")
        print(f"MedShield Evaluation — {tag.upper()}")
        print(f"{'='*50}")
        print(f"  Accuracy  : {metrics['accuracy']:.2f}%")
        print(f"  Precision : {metrics['precision']:.2f}%")
        print(f"  Recall    : {metrics['recall']:.2f}%")
        print(f"  F1-score  : {metrics['f1']:.2f}%")
        print(f"  FPR(macro): {metrics['fpr_macro']:.2f}%")
        if "roc_auc" in metrics and metrics["roc_auc"]:
            print(f"  ROC-AUC   : {metrics['roc_auc']:.2f}%")
        print()
        print(classification_report(
            y_true, y_pred,
            target_names=CLASS_NAMES,
            zero_division=0
        ))

        # Save CSV
        df = pd.DataFrame(report).T
        df.to_csv(
            os.path.join(self.output_dir,
                         f"{tag}_class_report.csv")
        )

        # Confusion matrix plot
        self._plot_confusion_matrix(cm, tag)

        return metrics

    def _plot_confusion_matrix(self, cm: np.ndarray,
                               tag: str) -> None:
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES,
                    yticklabels=CLASS_NAMES, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — {tag}")
        plt.tight_layout()
        path = os.path.join(self.output_dir,
                            f"{tag}_confusion_matrix.png")
        plt.savefig(path, dpi=150)
        plt.close()
        logger.info(f"Confusion matrix saved to {path}")

    def ablation_table(self, results: list) -> pd.DataFrame:
        """
        Build Table 2 (Ablation Study) from a list of dicts:
          [{"config": "...", "accuracy": ..., ...}, ...]
        """
        df = pd.DataFrame(results)
        df.to_csv(
            os.path.join(self.output_dir, "ablation_study.csv"),
            index=False
        )
        print("\nAblation Study (Table 2):")
        print(df.to_string(index=False))
        return df

    def latency_report(self, encoding_ms: float,
                       classification_ms: float,
                       blockchain_ms: float) -> None:
        """Print and save end-to-end latency breakdown (Table 8)."""
        total_edge = encoding_ms + classification_ms
        print(f"\n{'='*50}")
        print("End-to-End Inference Latency (Table 8)")
        print(f"{'='*50}")
        print(f"  DAE Encoding (β-CVAE+AE) : {encoding_ms:.1f} ms")
        print(f"  MEns Classification       : {classification_ms:.1f} ms")
        print(f"  Edge Total (detection)    : {total_edge:.1f} ms")
        print(f"  Blockchain Alert Log      : {blockchain_ms:.0f} ms "
              f"(async, non-blocking)")
        print(f"{'='*50}\n")

        df = pd.DataFrame([{
            "Component":              "DAE Encoding (β-CVAE+AE)",
            "Latency (ms)":          encoding_ms,
            "Blocking":              "Yes"
        }, {
            "Component":              "MEns Classification",
            "Latency (ms)":          classification_ms,
            "Blocking":              "Yes"
        }, {
            "Component":              "Edge Total",
            "Latency (ms)":          total_edge,
            "Blocking":              "Yes"
        }, {
            "Component":              "Blockchain Alert Logging",
            "Latency (ms)":          blockchain_ms,
            "Blocking":              "No (async)"
        }])
        df.to_csv(
            os.path.join(self.output_dir, "latency_report.csv"),
            index=False
        )
        logger.info("Latency report saved.")
