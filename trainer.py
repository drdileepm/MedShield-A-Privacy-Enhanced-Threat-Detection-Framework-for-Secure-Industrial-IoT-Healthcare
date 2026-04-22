"""
trainer.py
----------
Distributed worker-master training for MEns.
Splits decision trees across worker nodes, aggregates into final MEns.
"""

import numpy as np
import joblib
import os
import time
from sklearn.ensemble import RandomForestClassifier
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

logger = logging.getLogger(__name__)


def _train_worker(worker_id: int, Z: np.ndarray, y: np.ndarray,
                  n_trees: int, max_depth: int,
                  max_features: float, seed: int) -> RandomForestClassifier:
    """Train a partial forest on a worker node."""
    clf = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=max_depth,
        max_features=max_features,
        random_state=seed + worker_id,
        n_jobs=1,
        bootstrap=True
    )
    clf.fit(Z, y)
    logger.info(f"Worker {worker_id}: trained {n_trees} trees.")
    return clf


class DistributedTrainer:
    """
    Worker-master distributed training framework.
    Distributes DTs across n_workers processes; master aggregates.

    Parameters
    ----------
    n_estimators : total number of Decision Trees (e.g. 47)
    n_workers    : number of parallel worker processes
    max_depth    : max tree depth (37)
    max_features : feature subset ratio (0.5)
    """

    def __init__(self, n_estimators: int = 47,
                 n_workers: int = 4,
                 max_depth: int = 37,
                 max_features: float = 0.5,
                 random_state: int = 42):
        self.n_estimators = n_estimators
        self.n_workers = n_workers
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.global_model = None

    def train(self, Z: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
        """Distribute training and aggregate into a single MEns model."""
        trees_per_worker = self.n_estimators // self.n_workers
        remainder = self.n_estimators % self.n_workers

        t_start = time.time()
        partial_forests = []

        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {}
            for i in range(self.n_workers):
                n_trees = trees_per_worker + (1 if i < remainder else 0)
                f = executor.submit(
                    _train_worker, i, Z, y, n_trees,
                    self.max_depth, self.max_features, self.random_state
                )
                futures[f] = i

            for future in as_completed(futures):
                wid = futures[future]
                try:
                    partial_forests.append(future.result())
                    logger.info(f"Worker {wid} completed.")
                except Exception as e:
                    logger.error(f"Worker {wid} failed: {e}")

        # Aggregate all estimators into global model
        self.global_model = partial_forests[0]
        for pf in partial_forests[1:]:
            self.global_model.estimators_ += pf.estimators_
        self.global_model.n_estimators = len(
            self.global_model.estimators_
        )

        elapsed = time.time() - t_start
        logger.info(
            f"Distributed training complete | "
            f"{self.n_workers} workers | "
            f"{self.n_estimators} trees | "
            f"Time: {elapsed:.1f}s"
        )
        return self.global_model

    def save(self, path: str = "outputs/models/mens_distributed.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.global_model, path)
        logger.info(f"Distributed MEns saved to {path}")
