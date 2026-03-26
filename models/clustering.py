"""
Clustering Module — HDBSCAN on CNN Embeddings
==============================================
Extracts penultimate features from the backbone, applies StandardScaler
and optional PCA, then fits HDBSCAN to discover cluster structure.
Cluster labels and membership probabilities are appended as features.
"""

import logging

import hdbscan
import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ClusteringPipeline:
    """
    End-to-end clustering pipeline:
        Raw features → StandardScaler → (PCA) → HDBSCAN

    After fitting, call `transform()` to get cluster labels + probabilities.
    """

    def __init__(
        self,
        use_pca: bool = True,
        pca_components: int = 128,
        min_cluster_size: int = 15,
        min_samples: int = 5,
        metric: str = "euclidean",
    ):
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=pca_components) if use_pca else None
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            prediction_data=True,
        )

    # ── Extract features using backbone ─────────────────────────────
    @staticmethod
    def extract_features(
        backbone: torch.nn.Module,
        dataloader: DataLoader,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run the backbone in eval mode and collect penultimate features.

        Returns:
            features: (N, D) array of embeddings
            labels:   (N,)   array of ground truth labels
        """
        backbone.eval()
        all_features, all_labels = [], []

        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Extracting features"):
                images = images.to(device)
                feats = backbone.extract_features(images)
                all_features.append(feats.cpu().numpy())
                all_labels.append(labels.numpy())

        return np.concatenate(all_features), np.concatenate(all_labels)

    # ── Fit pipeline ────────────────────────────────────────────────
    def fit(self, features: np.ndarray) -> np.ndarray:
        """
        Fit scaler, PCA, and HDBSCAN on the training features.

        Returns:
            cluster_features: (N, 2) — [cluster_label, membership_probability]
        """
        logger.info("Fitting StandardScaler …")
        scaled = self.scaler.fit_transform(features)

        if self.use_pca:
            # Clamp PCA components to available feature count
            actual_components = min(self.pca_components, scaled.shape[1])
            if actual_components != self.pca.n_components:
                self.pca = PCA(n_components=actual_components)
            logger.info("Fitting PCA (components=%d) …", actual_components)
            scaled = self.pca.fit_transform(scaled)

        logger.info("Fitting HDBSCAN …")
        self.clusterer.fit(scaled)

        n_clusters = len(set(self.clusterer.labels_)) - (
            1 if -1 in self.clusterer.labels_ else 0
        )
        noise_count = (self.clusterer.labels_ == -1).sum()
        logger.info("Found %d clusters, %d noise points", n_clusters, noise_count)

        return np.column_stack(
            [self.clusterer.labels_, self.clusterer.probabilities_]
        )

    # ── Transform new data ──────────────────────────────────────────
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Apply fitted scaler/PCA and predict clusters with HDBSCAN.

        Returns:
            cluster_features: (N, 2) — [cluster_label, membership_probability]
        """
        scaled = self.scaler.transform(features)
        if self.use_pca:
            scaled = self.pca.transform(scaled)

        labels, probabilities = hdbscan.approximate_predict(
            self.clusterer, scaled
        )
        return np.column_stack([labels, probabilities])

    # ── Persistence ─────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Save the full clustering pipeline to disk."""
        joblib.dump(
            {
                "scaler": self.scaler,
                "pca": self.pca,
                "clusterer": self.clusterer,
                "use_pca": self.use_pca,
                "pca_components": self.pca_components,
            },
            path,
        )
        logger.info("Clustering pipeline saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "ClusteringPipeline":
        """Load a saved clustering pipeline from disk."""
        data = joblib.load(path)
        pipeline = cls(
            use_pca=data["use_pca"],
            pca_components=data["pca_components"],
        )
        pipeline.scaler = data["scaler"]
        pipeline.pca = data["pca"]
        pipeline.clusterer = data["clusterer"]
        logger.info("Clustering pipeline loaded ← %s", path)
        return pipeline
