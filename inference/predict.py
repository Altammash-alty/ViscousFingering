"""
Prediction Module — Full Pipeline Inference
============================================
Loads all saved models and runs the complete hybrid pipeline
on a single image or a batch of images.

Usage (CLI):
    python -m inference.predict --image path/to/image.jpg --config configs/config.yaml

Usage (Python):
    from inference.predict import HybridPredictor
    predictor = HybridPredictor("configs/config.yaml")
    result = predictor.predict("path/to/image.jpg")
"""

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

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


class HybridPredictor:
    """
    End-to-end predictor that loads all saved artefacts and
    runs the full hybrid pipeline on new images.
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        save_dir = self.cfg["paths"]["saved_models"]

        # ── Load metadata ───────────────────────────────────────
        with open(os.path.join(save_dir, "ensemble_meta.yaml")) as f:
            meta = yaml.safe_load(f)
        self.num_classes = meta["num_classes"]
        self.class_names = meta["class_names"]
        self.feature_dim = meta["feature_dim"]
        self.secondary_input_dim = meta["secondary_input_dim"]

        # ── Load backbone ───────────────────────────────────────
        self.backbone = BackboneModel(
            model_name=self.cfg["backbone"]["model_name"],
            num_classes=self.num_classes,
            pretrained=False,
            freeze_ratio=self.cfg["backbone"]["freeze_ratio"],
            dropout=self.cfg["backbone"]["dropout"],
        )
        self.backbone.load_state_dict(
            torch.load(os.path.join(save_dir, "backbone_best.pth"), map_location=self.device)
        )
        self.backbone.to(self.device)
        self.backbone.eval()

        # ── Load clustering pipeline ────────────────────────────
        self.cluster_pipe = ClusteringPipeline.load(
            os.path.join(save_dir, "clustering_pipeline.joblib")
        )

        # ── Load secondary models ───────────────────────────────
        self.lgbm = LightGBMClassifier.load(
            os.path.join(save_dir, "lightgbm.joblib"), self.num_classes
        )
        self.lr_model = LogisticRegressionClassifier.load(
            os.path.join(save_dir, "logistic_regression.joblib")
        )
        self.mlp = SmallMLP.load_from_checkpoint(
            os.path.join(save_dir, "mlp.ckpt"),
            input_dim=self.secondary_input_dim,
            num_classes=self.num_classes,
        )
        self.mlp.eval()

        # ── Load fusion model ──────────────────────────────────
        self.fusion = FusionModel.load(
            os.path.join(save_dir, "fusion_model.joblib")
        )

        # ── Image transform ────────────────────────────────────
        image_size = self.cfg["dataset"]["image_size"]
        self.transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        logger.info("HybridPredictor ready (%d classes)", self.num_classes)

    # ── Predict on a single image ───────────────────────────────
    def predict(self, image_path: str) -> dict:
        """
        Run full hybrid pipeline on a single image.

        Returns:
            {
                "predicted_class": str,
                "confidence": float,
                "all_probabilities": {class_name: prob, ...}
            }
        """
        # Preprocess
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # 1. CNN logits + features
            logits = self.backbone(tensor).cpu().numpy()            # (1, C)
            features = self.backbone.extract_features(tensor).cpu().numpy()  # (1, D)

        # 2. Clustering features
        cluster_feats = self.cluster_pipe.transform(features)       # (1, 2)

        # 3. Secondary model inputs
        secondary_input = np.concatenate([features, cluster_feats], axis=1)

        # 4. Secondary model predictions
        lgbm_proba = self.lgbm.predict_proba(secondary_input)       # (1, C)
        mlp_input = torch.tensor(secondary_input, dtype=torch.float32)
        with torch.no_grad():
            mlp_proba = torch.softmax(self.mlp(mlp_input), dim=1).numpy()

        # 5. Fusion
        fused = FusionModel.build_fusion_features(
            logits, cluster_feats, lgbm_proba, mlp_proba
        )
        proba = self.fusion.predict_proba(fused)[0]
        pred_idx = int(proba.argmax())

        return {
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(proba[pred_idx]), 4),
            "all_probabilities": {
                name: round(float(p), 4)
                for name, p in zip(self.class_names, proba)
            },
        }


# ── CLI ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hybrid prediction on an image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    predictor = HybridPredictor(args.config)
    result = predictor.predict(args.image)
    print(json.dumps(result, indent=2))
