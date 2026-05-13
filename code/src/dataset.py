"""
Dataset classes and data loading utilities.
Loads images from folder, applies transforms, and creates DataLoaders.
"""
import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import albumentations as A
from albumentations.pytorch import ToTensorV2


def _sorted_by_keyword(path, keyword):
    return sorted([f for f in os.listdir(path) if keyword in f])


def load_data(data_dir, image_keyword="ori", eye_keyword="eye", orb_keyword="orb",
              image_size=512):
    """Load all images and masks from a directory."""
    image_filenames = _sorted_by_keyword(data_dir, image_keyword)
    eye_filenames = _sorted_by_keyword(data_dir, eye_keyword)
    orb_filenames = _sorted_by_keyword(data_dir, orb_keyword)

    x, y1, y2 = [], [], []

    for fname in image_filenames:
        img = Image.open(os.path.join(data_dir, fname)).convert("RGB")
        img = img.resize((image_size, image_size), Image.Resampling.NEAREST)
        x.append(np.array(img))

    for fname in eye_filenames:
        mask = Image.open(os.path.join(data_dir, fname)).convert("L")
        mask = mask.resize((image_size, image_size), Image.Resampling.NEAREST)
        y1.append(np.array(mask))

    for fname in orb_filenames:
        mask = Image.open(os.path.join(data_dir, fname)).convert("L")
        mask = mask.resize((image_size, image_size), Image.Resampling.NEAREST)
        y2.append(np.array(mask))

    x = np.array(x)
    y1 = (np.array(y1) > 0).astype(np.uint8)
    y2 = (np.array(y2) > 0).astype(np.uint8)

    # Orbit ring = orbit region excluding eye region
    y_ring = np.zeros_like(y2, dtype=np.uint8)
    y_ring[(y2 == 1) & (y1 == 0)] = 1

    return x, y1, y_ring


def build_transforms(cfg):
    """Build train and val transforms from config."""
    aug_cfg = cfg.get("augmentation", {})
    norm_mean = aug_cfg.get("mean", [0.5, 0.5, 0.5])
    norm_std = aug_cfg.get("std", [0.5, 0.5, 0.5])

    affine_cfg = aug_cfg.get("affine", {})
    hflip_p = aug_cfg.get("horizontal_flip_p", 0.5)
    rot90_p = aug_cfg.get("random_rotate90_p", 0.5)

    extra_targets = {"mask_eye": "mask", "mask_orb": "mask"}

    # --- Train transforms ---
    train_list = []

    if hflip_p > 0:
        train_list.append(A.HorizontalFlip(p=hflip_p))
    if rot90_p > 0:
        train_list.append(A.RandomRotate90(p=rot90_p))

    train_list.append(
        A.Affine(
            scale=tuple(affine_cfg.get("scale", [0.7, 1.0])),
            rotate=tuple(affine_cfg.get("rotate", [-30, 30])),
            translate_percent=tuple(affine_cfg.get("translate_percent", [0.05, 0.05])),
            p=affine_cfg.get("p", 0.5),
            interpolation=1,
            mask_interpolation=0,
        )
    )

    train_list.extend([
        A.Normalize(mean=norm_mean, std=norm_std),
        ToTensorV2(),
    ])

    train_transform = A.Compose(train_list, additional_targets=extra_targets)

    # --- Val transforms ---
    val_transform = A.Compose(
        [A.Normalize(mean=norm_mean, std=norm_std), ToTensorV2()],
        additional_targets=extra_targets,
    )

    return train_transform, val_transform


class SegDataset(Dataset):
    """Dataset for dual-head segmentation (eye + orbit ring)."""

    def __init__(self, images, masks_eye, masks_orb, transform=None):
        self.images = images
        self.masks_eye = masks_eye
        self.masks_orb = masks_orb
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask_eye = self.masks_eye[idx]
        mask_orb = self.masks_orb[idx]

        if self.transform is not None:
            augmented = self.transform(
                image=image, mask_eye=mask_eye, mask_orb=mask_orb
            )
            image = augmented["image"]
            mask_eye = augmented["mask_eye"]
            mask_orb = augmented["mask_orb"]

        return image, mask_eye.long(), mask_orb.long()


def build_dataloaders(x, y_eye, y_ring, cfg):
    """Build train/val/test dataloaders with optional held-out test set.

    If test_split > 0: hold out test_set, then split remaining into train/val.
    If val_split > 0: split remaining into train/val.
    Otherwise: use all data for train only.
    """
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    test_split = data_cfg.get("test_split", 0.0)
    val_split = train_cfg.get("val_split", 0.0)
    batch_size = train_cfg.get("batch_size", 8)
    num_workers = train_cfg.get("num_workers", 0)
    seed = cfg.get("seed", 42)

    train_transform, val_transform = build_transforms(cfg)

    # --- Hold out test set ---
    if test_split > 0:
        x_remain, x_test, ye_remain, ye_test, yr_remain, yr_test = train_test_split(
            x, y_eye, y_ring,
            test_size=test_split,
            random_state=seed,
            shuffle=True,
        )
        test_dataset = SegDataset(x_test, ye_test, yr_test, transform=val_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        x_remain, ye_remain, yr_remain = x, y_eye, y_ring
        test_loader = None

    # --- Split remaining into train / val ---
    if val_split > 0:
        x_train, x_val, ye_train, ye_val, yr_train, yr_val = train_test_split(
            x_remain, ye_remain, yr_remain,
            test_size=val_split,
            random_state=seed,
            shuffle=True,
        )
        train_dataset = SegDataset(x_train, ye_train, yr_train, transform=train_transform)
        val_dataset = SegDataset(x_val, ye_val, yr_val, transform=val_transform)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_dataset = SegDataset(x_remain, ye_remain, yr_remain, transform=train_transform)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = None

    return train_loader, val_loader, test_loader


def build_kfold_dataloaders(x, y_eye, y_ring, cfg, fold_index=0):
    """Build dataloaders for a specific fold in K-fold cross-validation.

    First holds out test_split, then splits remaining into K folds.
    Returns (train_loader, val_loader, test_loader) for the given fold_index.

    Args:
        x, y_eye, y_ring: data arrays
        cfg: config dict
        fold_index: which fold to use as validation (0 to K-1)
    """
    from sklearn.model_selection import KFold

    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    test_split = data_cfg.get("test_split", 0.0)
    k_fold = data_cfg.get("k_fold", 1)
    batch_size = train_cfg.get("batch_size", 8)
    num_workers = train_cfg.get("num_workers", 0)
    seed = cfg.get("seed", 42)

    if fold_index < 0 or fold_index >= k_fold:
        raise ValueError(f"fold_index {fold_index} out of range for k_fold={k_fold}")

    train_transform, val_transform = build_transforms(cfg)

    # --- Hold out test set ---
    if test_split > 0:
        x_trainval, x_test, ye_tv, ye_test, yr_tv, yr_test = train_test_split(
            x, y_eye, y_ring,
            test_size=test_split,
            random_state=seed,
            shuffle=True,
        )
        test_dataset = SegDataset(x_test, ye_test, yr_test, transform=val_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        x_trainval, ye_tv, yr_tv = x, y_eye, y_ring
        test_loader = None

    # --- K-fold split on train+val ---
    kf = KFold(n_splits=k_fold, shuffle=True, random_state=seed)
    folds = list(kf.split(x_trainval))

    train_idx, val_idx = folds[fold_index]
    x_train = x_trainval[train_idx]
    ye_train = ye_tv[train_idx]
    yr_train = yr_tv[train_idx]
    x_val = x_trainval[val_idx]
    ye_val = ye_tv[val_idx]
    yr_val = yr_tv[val_idx]

    train_dataset = SegDataset(x_train, ye_train, yr_train, transform=train_transform)
    val_dataset = SegDataset(x_val, ye_val, yr_val, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
