"""
Train Ensemble — Clustering + Secondary Models + Fusion Meta-Learner
====================================================================
Assumes the backbone has already been trained. This script:
1. Loads the trained backbone (feature extractor).
2. Extracts embeddings from train / val / test sets.
3. Fits the HDBSCAN clustering pipeline.
4. Trains LightGBM, Logistic Regression, and Small MLP.
5. Builds fusion features and trains the meta-learner.
6. Evaluates on the test set.
7. Saves all artefacts.

Usage:
    python -m training.train_ensemble --config configs/config.yaml
"""

import argparse
import logging
import os
import sys

import numpy as np
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.backbone import BackboneModel
from models.clustering import ClusteringPipeline
from models.fusion import FusionModel
from models.secondary_models import (
    LightGBMClassifier,
    LogisticRegressionClassifier,
    SmallMLP,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def eval_transforms(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_cnn_logits(
    model: BackboneModel, dataloader: DataLoader, device: torch.device
) -> np.ndarray:
    """Run full forward pass to get raw logits."""
    model.eval()
    all_logits = []
    with torch.no_grad():
        for images, _ in dataloader:
            logits = model(images.to(device))
            all_logits.append(logits.cpu().numpy())
    return np.concatenate(all_logits)


def train_ensemble(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = cfg["paths"]["saved_models"]
    os.makedirs(save_dir, exist_ok=True)
    image_size = cfg["dataset"]["image_size"]

    # ── Load class names ────────────────────────────────────────
    with open(os.path.join(save_dir, "class_names.yaml")) as f:
        class_info = yaml.safe_load(f)
    class_names = class_info["classes"]
    num_classes = len(class_names)
    logger.info("Loaded %d classes: %s", num_classes, class_names)

    # ── Load trained backbone ───────────────────────────────────
    backbone_path = os.path.join(save_dir, "backbone_best.pth")
    backbone = BackboneModel(
        model_name=cfg["backbone"]["model_name"],
        num_classes=num_classes,
        pretrained=False,
        freeze_ratio=cfg["backbone"]["freeze_ratio"],
        dropout=cfg["backbone"]["dropout"],
    )
    backbone.load_state_dict(torch.load(backbone_path, map_location=device))
    backbone.to(device)
    backbone.eval()
    logger.info("Backbone loaded ← %s", backbone_path)

    # ── Datasets ────────────────────────────────────────────────
    tfm = eval_transforms(image_size)
    train_ds = datasets.ImageFolder(cfg["dataset"]["train_path"], transform=tfm)
    val_ds = datasets.ImageFolder(cfg["dataset"]["val_path"], transform=tfm)

    # Test set is optional
    test_path = cfg["dataset"].get("test_path", "")
    has_test = test_path and os.path.isdir(test_path)

    bs = cfg["training"]["batch_size"]
    nw = cfg["dataset"]["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    if has_test:
        test_ds = datasets.ImageFolder(test_path, transform=tfm)
        test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    # ════════════════════════════════════════════════════════════
    # Step 1: Extract embeddings + logits
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 1: Feature extraction ═══")
    train_feats, train_labels = ClusteringPipeline.extract_features(backbone, train_loader, device)
    val_feats, val_labels = ClusteringPipeline.extract_features(backbone, val_loader, device)

    train_logits = get_cnn_logits(backbone, train_loader, device)
    val_logits = get_cnn_logits(backbone, val_loader, device)

    if has_test:
        test_feats, test_labels = ClusteringPipeline.extract_features(backbone, test_loader, device)
        test_logits = get_cnn_logits(backbone, test_loader, device)

    logger.info("Train features shape: %s", train_feats.shape)

    # ════════════════════════════════════════════════════════════
    # Step 2: Clustering
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 2: Clustering (HDBSCAN) ═══")
    cluster_pipe = ClusteringPipeline(
        use_pca=cfg["embedding"]["use_pca"],
        pca_components=cfg["embedding"]["pca_components"],
        min_cluster_size=cfg["clustering"]["min_cluster_size"],
        min_samples=cfg["clustering"]["min_samples"],
        metric=cfg["clustering"]["metric"],
    )
    train_cluster = cluster_pipe.fit(train_feats)
    val_cluster = cluster_pipe.transform(val_feats)
    if has_test:
        test_cluster = cluster_pipe.transform(test_feats)

    cluster_pipe.save(os.path.join(save_dir, "clustering_pipeline.joblib"))

    # ════════════════════════════════════════════════════════════
    # Step 3: Prepare secondary model inputs
    # ════════════════════════════════════════════════════════════
    # Input to secondary models = CNN features + cluster features
    train_secondary_input = np.concatenate([train_feats, train_cluster], axis=1)
    val_secondary_input = np.concatenate([val_feats, val_cluster], axis=1)
    if has_test:
        test_secondary_input = np.concatenate([test_feats, test_cluster], axis=1)

    logger.info("Secondary input shape: %s", train_secondary_input.shape)

    # ════════════════════════════════════════════════════════════
    # Step 4a: LightGBM
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 4a: LightGBM ═══")
    lgbm = LightGBMClassifier(
        num_classes=num_classes,
        **cfg["secondary"]["lightgbm"],
    )
    lgbm.fit(train_secondary_input, train_labels)
    lgbm.save(os.path.join(save_dir, "lightgbm.joblib"))

    train_lgbm_proba = lgbm.predict_proba(train_secondary_input)
    val_lgbm_proba = lgbm.predict_proba(val_secondary_input)
    if has_test:
        test_lgbm_proba = lgbm.predict_proba(test_secondary_input)

    lgbm_val_acc = accuracy_score(val_labels, val_lgbm_proba.argmax(1))
    logger.info("LightGBM val accuracy: %.4f", lgbm_val_acc)

    # ════════════════════════════════════════════════════════════
    # Step 4b: Logistic Regression
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 4b: Logistic Regression ═══")
    lr_model = LogisticRegressionClassifier(
        C=cfg["secondary"]["logistic_regression"]["C"],
        max_iter=cfg["secondary"]["logistic_regression"]["max_iter"],
    )
    lr_model.fit(train_secondary_input, train_labels)
    lr_model.save(os.path.join(save_dir, "logistic_regression.joblib"))

    lr_val_acc = accuracy_score(
        val_labels, lr_model.predict_proba(val_secondary_input).argmax(1)
    )
    logger.info("LogisticRegression val accuracy: %.4f", lr_val_acc)

    # ════════════════════════════════════════════════════════════
    # Step 4c: Small MLP
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 4c: Small MLP ═══")
    input_dim = train_secondary_input.shape[1]
    mlp = SmallMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=cfg["secondary"]["mlp"]["hidden_dim"],
        dropout=cfg["secondary"]["mlp"]["dropout"],
        learning_rate=cfg["secondary"]["mlp"]["learning_rate"],
    )

    # Wrap in TensorDataset for Lightning
    mlp_train_ds = TensorDataset(
        torch.tensor(train_secondary_input, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.long),
    )
    mlp_val_ds = TensorDataset(
        torch.tensor(val_secondary_input, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.long),
    )
    mlp_train_loader = DataLoader(mlp_train_ds, batch_size=bs, shuffle=True)
    mlp_val_loader = DataLoader(mlp_val_ds, batch_size=bs, shuffle=False)

    mlp_trainer = pl.Trainer(
        max_epochs=cfg["secondary"]["mlp"]["max_epochs"],
        accelerator="auto",
        devices=1,
        callbacks=[EarlyStopping(monitor="mlp_val_loss", patience=5, mode="min")],
        enable_progress_bar=True,
        log_every_n_steps=5,
    )
    mlp_trainer.fit(mlp, mlp_train_loader, mlp_val_loader)

    # Save MLP
    mlp_save_path = os.path.join(save_dir, "mlp.ckpt")
    mlp_trainer.save_checkpoint(mlp_save_path)
    logger.info("MLP saved → %s", mlp_save_path)

    # Get MLP probabilities
    mlp.eval()
    with torch.no_grad():
        train_mlp_proba = torch.softmax(
            mlp(torch.tensor(train_secondary_input, dtype=torch.float32)), dim=1
        ).numpy()
        val_mlp_proba = torch.softmax(
            mlp(torch.tensor(val_secondary_input, dtype=torch.float32)), dim=1
        ).numpy()
        if has_test:
            test_mlp_proba = torch.softmax(
                mlp(torch.tensor(test_secondary_input, dtype=torch.float32)), dim=1
            ).numpy()

    mlp_val_acc = accuracy_score(val_labels, val_mlp_proba.argmax(1))
    logger.info("MLP val accuracy: %.4f", mlp_val_acc)

    # ════════════════════════════════════════════════════════════
    # Step 5: Fusion meta-learner
    # ════════════════════════════════════════════════════════════
    logger.info("═══ Step 5: Fusion meta-learner ═══")
    fusion = FusionModel(
        C=cfg["fusion"]["C"],
        max_iter=cfg["fusion"]["max_iter"],
    )

    train_fused = FusionModel.build_fusion_features(
        train_logits, train_cluster, train_lgbm_proba, train_mlp_proba
    )
    val_fused = FusionModel.build_fusion_features(
        val_logits, val_cluster, val_lgbm_proba, val_mlp_proba
    )

    fusion.fit(train_fused, train_labels)
    fusion.save(os.path.join(save_dir, "fusion_model.joblib"))

    # ── Validation evaluation ───────────────────────────────────
    val_preds = fusion.predict(val_fused)
    val_acc = accuracy_score(val_labels, val_preds)
    logger.info("═══ FUSION Validation Accuracy: %.4f ═══", val_acc)
    logger.info("\n%s", classification_report(
        val_labels, val_preds, target_names=class_names
    ))

    # ── Test evaluation (if available) ──────────────────────────
    if has_test:
        logger.info("═══ Step 6: Test evaluation ═══")
        test_fused = FusionModel.build_fusion_features(
            test_logits, test_cluster, test_lgbm_proba, test_mlp_proba
        )
        test_preds = fusion.predict(test_fused)
        test_acc = accuracy_score(test_labels, test_preds)
        logger.info("═══ FUSION Test Accuracy: %.4f ═══", test_acc)
        logger.info("\n%s", classification_report(
            test_labels, test_preds, target_names=class_names
        ))

    # ── Save metadata ──────────────────────────────────────────
    meta = {
        "num_classes": num_classes,
        "class_names": class_names,
        "feature_dim": int(train_feats.shape[1]),
        "secondary_input_dim": int(input_dim),
        "val_accuracy": float(val_acc),
    }
    if has_test:
        meta["test_accuracy"] = float(test_acc)
    with open(os.path.join(save_dir, "ensemble_meta.yaml"), "w") as f:
        yaml.dump(meta, f)
    logger.info("Metadata saved → ensemble_meta.yaml")
    logger.info("═══ Ensemble training complete! ═══")


# ── CLI ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the ensemble (clustering + secondary + fusion)")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    train_ensemble(args.config)
