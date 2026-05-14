"""
Data loading and augmentation pipeline for MS-CATNet.
Matches the preprocessing described in Section 4.2 of the paper.
"""

from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

# -------------------------------------------------------------------------
# Constants (paper Section 4.2)
# -------------------------------------------------------------------------
IMG_SIZE   = 224
BATCH_SIZE = 16

# Paper uses ImageNet statistics for normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# -------------------------------------------------------------------------
# Transforms
# -------------------------------------------------------------------------

def get_train_transform() -> transforms.Compose:
    """Training augmentation (Section 4.2)."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.9, 1.1)),
        transforms.RandomErasing(p=0.10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_val_transform() -> transforms.Compose:
    """Validation / test transform — no augmentation."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# -------------------------------------------------------------------------
# Dataset builders
# -------------------------------------------------------------------------

def build_loaders(
    data_dir: str,
    batch_size: int = BATCH_SIZE,
    val_split: float = 0.10,
    test_split: float = 0.20,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Build stratified train / val / test DataLoaders.

    Follows the 70 / 10 / 20 partition described in Section 4.2.

    Returns:
        train_loader, val_loader, test_loader, class_names
    """
    dataset    = datasets.ImageFolder(data_dir)
    targets    = [s[1] for s in dataset.samples]
    class_names = dataset.classes
    n          = len(dataset)

    # First split off test set
    tr_val_idx, test_idx = train_test_split(
        range(n), stratify=targets,
        test_size=test_split, random_state=seed
    )
    tr_val_targets = [targets[i] for i in tr_val_idx]

    # Then split remaining into train / val
    val_frac = val_split / (1.0 - test_split)
    train_idx, val_idx = train_test_split(
        tr_val_idx, stratify=tr_val_targets,
        test_size=val_frac, random_state=seed
    )

    def _make_subset(idx, transform):
        sub = Subset(dataset, idx)
        sub.dataset = datasets.ImageFolder(data_dir, transform=transform)
        return sub

    train_ds = _make_subset(train_idx, get_train_transform())
    val_ds   = _make_subset(val_idx,   get_val_transform())
    test_ds  = _make_subset(test_idx,  get_val_transform())

    loader_kw = dict(num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **loader_kw)

    print(f"Dataset  : {data_dir}")
    print(f"Classes  : {class_names}")
    print(f"Train    : {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    return train_loader, val_loader, test_loader, class_names
