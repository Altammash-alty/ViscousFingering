"""
Backbone Module — Pretrained CNN Feature Extractor + Classifier
===============================================================
Uses timm for EfficientNet-B0 / ResNet18 with partial layer freezing,
dropout, label smoothing, and AdamW + ReduceLROnPlateau.
Wrapped in a PyTorch Lightning module for clean training loops.
"""

import timm
import torch
import torch.nn as nn
import pytorch_lightning as pl
import torchmetrics
from torch.optim.lr_scheduler import ReduceLROnPlateau


class BackboneModel(pl.LightningModule):
    """
    Pretrained backbone with a custom classification head.

    Architecture:
        timm backbone (frozen first 60%) → Global Pool → Dropout → FC → Logits

    Also supports feature extraction from the penultimate layer.
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 10,
        pretrained: bool = True,
        freeze_ratio: float = 0.6,
        dropout: float = 0.4,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        label_smoothing: float = 0.1,
        scheduler_patience: int = 3,
        scheduler_factor: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        # ── Load pretrained backbone from timm ──────────────────────
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0  # removes head
        )
        self.feature_dim = self.backbone.num_features

        # ── Freeze first N% of parameters ──────────────────────────
        all_params = list(self.backbone.parameters())
        freeze_count = int(len(all_params) * freeze_ratio)
        for param in all_params[:freeze_count]:
            param.requires_grad = False

        # ── Classification head ─────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

        # ── Loss with label smoothing ───────────────────────────────
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # ── Metrics ─────────────────────────────────────────────────
        self.train_acc = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.val_acc = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.test_acc = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes
        )
        self.val_f1 = torchmetrics.F1Score(
            task="multiclass", num_classes=num_classes, average="macro"
        )

    # ── Forward pass ────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate features (before the classification head)."""
        with torch.no_grad():
            return self.backbone(x)

    # ── Training step ───────────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        preds = logits.argmax(dim=1)
        self.train_acc(preds, labels)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    # ── Validation step ─────────────────────────────────────────────
    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        preds = logits.argmax(dim=1)
        self.val_acc(preds, labels)
        self.val_f1(preds, labels)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    # ── Test step ───────────────────────────────────────────────────
    def test_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        preds = logits.argmax(dim=1)
        self.test_acc(preds, labels)
        self.log("test_loss", loss, prog_bar=True)
        self.log("test_acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    # ── Optimizer & scheduler ───────────────────────────────────────
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=self.hparams.scheduler_patience,
            factor=self.hparams.scheduler_factor,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
            },
        }
