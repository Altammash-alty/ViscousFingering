"""
Secondary Models — LightGBM, Logistic Regression, Small MLP
============================================================
These models are trained on the concatenation of:
    CNN features + cluster features (label, probability)
Each produces class‑probability predictions that feed into the fusion layer.
"""

import logging

import joblib
import lightgbm as lgb
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# 1. LightGBM Wrapper
# ════════════════════════════════════════════════════════════════
class LightGBMClassifier:
    """Thin wrapper around LightGBM for the secondary model role."""

    def __init__(
        self,
        num_classes: int,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        num_leaves: int = 31,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
    ):
        params = {
            "objective": "multiclass" if num_classes > 2 else "binary",
            "num_class": num_classes if num_classes > 2 else 1,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "verbose": -1,
            "random_state": 42,
        }
        self.model = lgb.LGBMClassifier(**params)
        self.num_classes = num_classes

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        logger.info("Training LightGBM (%d samples) …", len(y))
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)
        logger.info("LightGBM saved → %s", path)

    @classmethod
    def load(cls, path: str, num_classes: int) -> "LightGBMClassifier":
        obj = cls(num_classes=num_classes)
        obj.model = joblib.load(path)
        logger.info("LightGBM loaded ← %s", path)
        return obj


# ════════════════════════════════════════════════════════════════
# 2. Logistic Regression Wrapper
# ════════════════════════════════════════════════════════════════
class LogisticRegressionClassifier:
    """Logistic Regression with input scaling."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver="lbfgs",
            random_state=42,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        logger.info("Training LogisticRegression (%d samples) …", len(y))
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def save(self, path: str) -> None:
        joblib.dump({"scaler": self.scaler, "model": self.model}, path)
        logger.info("LogisticRegression saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "LogisticRegressionClassifier":
        data = joblib.load(path)
        obj = cls()
        obj.scaler = data["scaler"]
        obj.model = data["model"]
        logger.info("LogisticRegression loaded ← %s", path)
        return obj


# ════════════════════════════════════════════════════════════════
# 3. Small MLP (PyTorch Lightning Module)
# ════════════════════════════════════════════════════════════════
class SmallMLP(pl.LightningModule):
    """
    Two-hidden-layer MLP for tabular (feature) classification.

    Architecture:
        Input → Linear(hidden) → ReLU → Dropout → Linear(hidden) → ReLU
        → Dropout → Linear(num_classes) → Logits
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.criterion = nn.CrossEntropyLoss()
        self.train_acc = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.val_acc = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.train_acc(logits.argmax(1), y)
        self.log("mlp_train_loss", loss, prog_bar=True)
        self.log("mlp_train_acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.val_acc(logits.argmax(1), y)
        self.log("mlp_val_loss", loss, prog_bar=True)
        self.log("mlp_val_acc", self.val_acc, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
