"""
Dataset Splitter — Script to split a raw image folder into train/val/test
========================================================================
Maintains ImageFolder structure:
    source/
        class1/*.jpg
        class2/*.jpg
    -->
    destination/
        train/class1/*.jpg ...
        val/class1/*.jpg ...
        test/class1/*.jpg ...

Usage:
    python scripts/split_dataset.py --source data/raw --dest data/split --ratios 0.8 0.1 0.1
"""

import argparse
import os
import random
import shutil
from pathlib import Path

def split_dataset(source_dir, dest_dir, ratios):
    train_pct, val_pct, test_pct = ratios
    assert abs(sum(ratios) - 1.0) < 1e-5, "Ratios must sum to 1.0"

    source_path = Path(source_dir)
    dest_path = Path(dest_dir)

    # Subfolders inside source (the classes)
    classes = [d for d in source_path.iterdir() if d.is_dir()]
    
    if not classes:
        print(f"No class folders found in {source_dir}. Ensure your images are in subfolders.")
        return

    print(f"Found {len(classes)} classes: {[c.name for c in classes]}")

    for mode in ['train', 'val', 'test']:
        for cls in classes:
            (dest_path / mode / cls.name).mkdir(parents=True, exist_ok=True)

    for cls in classes:
        images = [f for f in cls.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']]
        random.shuffle(images)

        num_images = len(images)
        train_idx = int(num_images * train_pct)
        val_idx = train_idx + int(num_images * val_pct)

        splits = {
            'train': images[:train_idx],
            'val': images[train_idx:val_idx],
            'test': images[val_idx:]
        }

        print(f"Class '{cls.name}': {len(images)} images -> {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test")

        for mode, file_list in splits.items():
            for f in file_list:
                shutil.copy(f, dest_path / mode / cls.name / f.name)

    print(f"\nSuccessfully split dataset into {dest_dir}!")
    print("Now update your configs/config.yaml with these absolute paths:")
    print(f"  train_path: {os.path.abspath(dest_path / 'train')}")
    print(f"  val_path: {os.path.abspath(dest_path / 'val')}")
    print(f"  test_path: {os.path.abspath(dest_path / 'test')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split ImageFolder dataset into Train/Val/Test")
    parser.add_argument("--source", type=str, required=True, help="Path to raw dataset folder")
    parser.add_argument("--dest", type=str, required=True, help="Path to output folder")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1], help="Ratios: train val test")
    
    args = parser.parse_args()
    split_dataset(args.source, args.dest, args.ratios)
