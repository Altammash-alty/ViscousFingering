"""
Fusion Module — Meta-Learner over All Model Outputs
====================================================
Concatenates predictions from:
    • CNN logits
    • Cluster features (label + probability)
    • LightGBM predicted probabilities
    • MLP predicted probabilities
Then trains a Logistic Regression meta-learner on top.
"""

import logging

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class FusionModel:
    """
    Stacking-style fusion meta-learner.

    Input vector per sample:
        [cnn_logits(C) | cluster_feats(2) | lgbm_proba(C) | mlp_proba(C)]
    Total width = 3 × num_classes + 2
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.scaler = StandardScaler()
        self.meta_learner = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver="lbfgs",
            random_state=42,
        )

    # ── Build fused feature matrix ──────────────────────────────────
    @staticmethod
    def build_fusion_features(
        cnn_logits: np.ndarray,
        cluster_features: np.ndarray,
        lgbm_proba: np.ndarray,
        mlp_proba: np.ndarray,
    ) -> np.ndarray:
        """
        Concatenate all model outputs into a single feature vector per sample.

        Args:
            cnn_logits:       (N, C) raw logits from the backbone
            cluster_features: (N, 2) cluster label + probability
            lgbm_proba:       (N, C) LightGBM class probabilities
            mlp_proba:        (N, C) MLP class probabilities

        Returns:
            fused: (N, 3C + 2) feature matrix
        """
        return np.concatenate(
            [cnn_logits, cluster_features, lgbm_proba, mlp_proba],
            axis=1,
        )

    # ── Fit ─────────────────────────────────────────────────────────
    def fit(self, fused_features: np.ndarray, labels: np.ndarray) -> None:
        logger.info(
            "Training fusion meta-learner on (%d, %d) features …",
            *fused_features.shape,
        )
        X = self.scaler.fit_transform(fused_features)
        self.meta_learner.fit(X, labels)
        train_acc = self.meta_learner.score(X, labels)
        logger.info("Fusion meta-learner train accuracy: %.4f", train_acc)

    # ── Predict ─────────────────────────────────────────────────────
    def predict(self, fused_features: np.ndarray) -> np.ndarray:
        X = self.scaler.transform(fused_features)
        return self.meta_learner.predict(X)

    def predict_proba(self, fused_features: np.ndarray) -> np.ndarray:
        X = self.scaler.transform(fused_features)
        return self.meta_learner.predict_proba(X)

    # ── Persistence ─────────────────────────────────────────────────
    def save(self, path: str) -> None:
        joblib.dump(
            {"scaler": self.scaler, "meta_learner": self.meta_learner}, path
        )
        logger.info("Fusion model saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "FusionModel":
        data = joblib.load(path)
        obj = cls()
        obj.scaler = data["scaler"]
        obj.meta_learner = data["meta_learner"]
        logger.info("Fusion model loaded ← %s", path)
        return obj
