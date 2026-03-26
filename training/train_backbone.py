"""
Train Backbone — CLI script for training the CNN feature extractor
===================================================================
Loads config, builds data loaders, and trains the backbone with
PyTorch Lightning (early stopping, mixed precision, checkpointing).

Usage:
    python -m training.train_backbone --config configs/config.yaml
"""

import argparse
import logging
import os
import sys

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.backbone import BackboneModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Data transforms ────────────────────────────────────────────
def get_transforms(image_size: int, is_train: bool = True) -> transforms.Compose:
    """Standard ImageNet-style augmentations for training, simple resize for eval."""
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── Main training routine ──────────────────────────────────────
def train(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(cfg["training"]["seed"])
    image_size = cfg["dataset"]["image_size"]
    save_dir = cfg["paths"]["saved_models"]
    os.makedirs(save_dir, exist_ok=True)

    # ── Datasets ────────────────────────────────────────────────
    train_ds = datasets.ImageFolder(
        cfg["dataset"]["train_path"],
        transform=get_transforms(image_size, is_train=True),
    )
    val_ds = datasets.ImageFolder(
        cfg["dataset"]["val_path"],
        transform=get_transforms(image_size, is_train=False),
    )

    num_classes = len(train_ds.classes)
    class_names = train_ds.classes
    logger.info("Classes (%d): %s", num_classes, class_names)
    logger.info("Train samples: %d  |  Val samples: %d", len(train_ds), len(val_ds))

    # Save class names for inference
    with open(os.path.join(save_dir, "class_names.yaml"), "w") as f:
        yaml.dump({"classes": class_names}, f)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["dataset"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["dataset"]["num_workers"],
        pin_memory=True,
    )

    # ── Model ───────────────────────────────────────────────────
    model = BackboneModel(
        model_name=cfg["backbone"]["model_name"],
        num_classes=num_classes,
        pretrained=cfg["backbone"]["pretrained"],
        freeze_ratio=cfg["backbone"]["freeze_ratio"],
        dropout=cfg["backbone"]["dropout"],
        learning_rate=cfg["backbone"]["learning_rate"],
        weight_decay=cfg["backbone"]["weight_decay"],
        label_smoothing=cfg["backbone"]["label_smoothing"],
        scheduler_patience=cfg["backbone"]["scheduler_patience"],
        scheduler_factor=cfg["backbone"]["scheduler_factor"],
    )

    # ── Callbacks ───────────────────────────────────────────────
    checkpoint_cb = ModelCheckpoint(
        dirpath=save_dir,
        filename="backbone-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val_loss",
        patience=cfg["training"]["early_stopping_patience"],
        mode="min",
        verbose=True,
    )

    # ── Trainer ─────────────────────────────────────────────────
    trainer = pl.Trainer(
        max_epochs=cfg["training"]["max_epochs"],
        accelerator="auto",
        devices=1,
        precision=cfg["training"]["precision"],
        accumulate_grad_batches=cfg["training"]["accumulate_grad_batches"],
        callbacks=[checkpoint_cb, early_stop_cb],
        log_every_n_steps=10,
        deterministic=True,
    )

    logger.info("Starting backbone training …")
    trainer.fit(model, train_loader, val_loader)

    # ── Save best model path ────────────────────────────────────
    best_path = checkpoint_cb.best_model_path
    logger.info("Best checkpoint: %s", best_path)

    # Also save as a simple state dict for easier loading
    best_model = BackboneModel.load_from_checkpoint(best_path)
    torch.save(best_model.state_dict(), os.path.join(save_dir, "backbone_best.pth"))
    logger.info("State dict saved → %s", os.path.join(save_dir, "backbone_best.pth"))

    # ── Export to TorchScript ───────────────────────────────────
    best_model.eval()
    scripted = torch.jit.script(best_model.backbone)
    script_path = os.path.join(save_dir, "backbone_scripted.pt")
    scripted.save(script_path)
    logger.info("TorchScript backbone saved → %s", script_path)


# ── CLI ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the CNN backbone")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    train(args.config)
