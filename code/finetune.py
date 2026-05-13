#!/usr/bin/env python
"""
Dual-Head U-Net++ Fine-tuning Script.

从实验目录读取 config.yaml 和 best.pth，确保配置与权重完全匹配。

Usage:
    # 从实验目录加载（推荐）
    python finetune.py --exp-dir experiments/exp_20260512_003108

    # 覆盖默认参数
    python finetune.py --exp-dir experiments/exp_20260512_003108 --epochs 100 --lr 5e-5

    # 手动指定（data-dir 必须与实验配置的数据目录不同）
    python finetune.py --data-dir ../NewData --checkpoint best.pth
"""
import os
import sys
import argparse
import yaml
import time
import json

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from src.models import build_model
from src.dataset import build_transforms, SegDataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split


# ─── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="DualHeadUNet++ Fine-tuning")
    # 方式1：从实验目录加载（推荐）
    parser.add_argument("--exp-dir", "-e", type=str, default=None,
                        help="Experiment directory containing config.yaml and checkpoints/")
    # 方式2：手动指定
    parser.add_argument("--data-dir", "-d", type=str, default=None,
                        help="Data directory (used when exp-dir not provided)")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Checkpoint path (used when exp-dir not provided)")
    # 训练参数覆盖
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=None,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate")
    parser.add_argument("--val-split", type=float, default=None,
                        help="Validation split ratio")
    parser.add_argument("--loss", type=str, default=None, choices=["ce", "dice"],
                        help="Loss function")
    # 输出
    parser.add_argument("--output-dir", "-o", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda/cpu")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    return parser.parse_args()


# ─── Config ─────────────────────────────────────────────────────────────────────

def load_exp_config(exp_dir):
    """从实验目录加载配置和检查点路径。"""
    config_path = os.path.join(exp_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config.yaml not found in {exp_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 查找 best.pth
    checkpoints_dir = os.path.join(exp_dir, "checkpoints")
    best_path = os.path.join(checkpoints_dir, "best.pth")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"best.pth not found in {checkpoints_dir}")

    return cfg, best_path


def merge_overrides(cfg, args):
    """合并 CLI 参数到配置（CLI 优先）。"""
    overrides = [
        ("training.num_epochs", args.epochs),
        ("training.batch_size", args.batch_size),
        ("training.lr", args.lr),
        ("training.val_split", args.val_split),
        ("training.loss", args.loss),
        ("seed", args.seed),
        ("device", args.device),
        ("output_dir", args.output_dir),
    ]
    for key, value in overrides:
        if value is not None:
            _set_nested(cfg, key, value)
    return cfg


def _set_nested(d, dotpath, value):
    keys = dotpath.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _get_nested(d, dotpath, default=None):
    for k in dotpath.split("."):
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d


# ─── Data loading ─────────────────────────────────────────────────────────────

def _sorted_by_keyword(path, keyword):
    return sorted([f for f in os.listdir(path) if keyword in f])


def load_data(data_dir, image_keyword, eye_keyword, orb_keyword, image_size=512):
    """加载图像和 mask。"""
    image_filenames = _sorted_by_keyword(data_dir, image_keyword)
    eye_filenames   = _sorted_by_keyword(data_dir, eye_keyword)
    orb_filenames   = _sorted_by_keyword(data_dir, orb_keyword)

    if len(image_filenames) == 0:
        raise FileNotFoundError(
            f"No images found with keyword '{image_keyword}' in {data_dir}"
        )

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

    x   = np.array(x)
    y1  = (np.array(y1) > 0).astype(np.uint8)
    y2  = (np.array(y2) > 0).astype(np.uint8)
    # Ring = orb - eye
    y_ring = np.zeros_like(y2, dtype=np.uint8)
    y_ring[(y2 == 1) & (y1 == 0)] = 1
    return x, y1, y_ring


# ─── Loss ──────────────────────────────────────────────────────────────────────

def build_criterion(loss_type="ce"):
    if loss_type == "dice":
        from src.losses import DiceLoss
        return DiceLoss(smooth=1.0)
    else:
        return nn.CrossEntropyLoss()


def _compute_loss(criterion, logits, targets):
    if isinstance(logits, tuple):
        weights = [1.0, 0.5, 0.25]
        loss = sum(w * criterion(lgt, targets) for lgt, w in zip(logits, weights))
        return loss
    return criterion(logits, targets)


# ─── Metrics ───────────────────────────────────────────────────────────────────

def dice_score_binary(pred, gt, eps=1e-6):
    pred = pred.astype(np.uint8)
    gt   = gt.astype(np.uint8)
    inter = int((pred * gt).sum())
    union = int(pred.sum()) + int(gt.sum())
    if union == 0:
        return np.nan
    return (2 * inter + eps) / (union + eps)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    dice_eye_list, dice_orb_list = [], []
    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X   = batch_X.to(device, non_blocking=True)
        logits_eye, logits_orb = model(batch_X)
        if isinstance(logits_eye, tuple):
            logits_eye = logits_eye[0]
        if isinstance(logits_orb, tuple):
            logits_orb = logits_orb[0]
        pred_eye = torch.argmax(logits_eye, dim=1).cpu().numpy()
        pred_orb = torch.argmax(logits_orb, dim=1).cpu().numpy()
        for i in range(pred_eye.shape[0]):
            dice_eye_list.append(dice_score_binary(pred_eye[i], batch_eye.numpy()[i]))
            dice_orb_list.append(dice_score_binary(pred_orb[i], batch_orb.numpy()[i]))
    dice_eye = float(np.nanmean(dice_eye_list)) if dice_eye_list else 0.0
    dice_orb = float(np.nanmean(dice_orb_list)) if dice_orb_list else 0.0
    return {"dice_eye": dice_eye, "dice_orb": dice_orb, "dice_avg": (dice_eye + dice_orb) / 2}


# ─── Training ──────────────────────────────────────────────────────────────────

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, n = 0.0, 0
    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X   = batch_X.to(device, non_blocking=True)
        batch_eye = batch_eye.to(device, non_blocking=True)
        batch_orb = batch_orb.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits_eye, logits_orb = model(batch_X)
        loss = _compute_loss(criterion, logits_eye, batch_eye)
        loss += _compute_loss(criterion, logits_orb, batch_orb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / n


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 加载配置 ──
    if args.exp_dir:
        print(f"Loading from experiment directory: {args.exp_dir}")
        exp_dir = os.path.abspath(args.exp_dir)
        cfg, checkpoint = load_exp_config(exp_dir)
        cfg = merge_overrides(cfg, args)

        # 微调数据目录（必须手动指定，不复用训练数据）
        if args.data_dir:
            data_dir = os.path.abspath(args.data_dir)
        else:
            raise ValueError("--data-dir is required for fine-tuning")
    else:
        # 手动模式
        if not args.data_dir or not args.checkpoint:
            raise ValueError("Either --exp-dir or both --data-dir and --checkpoint are required")
        data_dir = os.path.abspath(args.data_dir)
        checkpoint = os.path.abspath(args.checkpoint)
        cfg = {"model": {"in_channels": 3, "num_classes": 2, "channels": [8, 16, 32, 64], "variant": "standard"}}
        cfg = merge_overrides(cfg, args)

    # ── 设备 ──
    device_str = _get_nested(cfg, "device")
    if device_str is None or device_str == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"Device: {device}")

    # ── 种子 ──
    seed = _get_nested(cfg, "seed", 42)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # ── 输出目录 ──
    output_dir = _get_nested(cfg, "output_dir")
    if not output_dir:
        exp_name = os.path.basename(os.path.normpath(args.exp_dir)) if args.exp_dir else "finetune"
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("experiments", f"{exp_name}_finetune_{ts}")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    print(f"Output: {output_dir}")

    # ── 训练参数 ──
    num_epochs  = _get_nested(cfg, "training.num_epochs", 50)
    batch_size  = _get_nested(cfg, "training.batch_size", 4)
    lr          = _get_nested(cfg, "training.lr", 1e-4)
    val_split   = _get_nested(cfg, "training.val_split", 0.1)
    loss_type   = _get_nested(cfg, "training.loss", "ce")
    num_workers = _get_nested(cfg, "training.num_workers", 0)

    # ── 数据参数 ──
    image_size = _get_nested(cfg, "data.image_size", 512)
    image_kw   = _get_nested(cfg, "data.image_keyword", "original figure")
    eye_kw     = _get_nested(cfg, "data.eye_keyword", "eye")
    orb_kw     = _get_nested(cfg, "data.orb_keyword", "orbital region")

    # ── 加载数据 ──
    print(f"\nLoading data from: {data_dir}")
    x, y_eye, y_ring = load_data(data_dir, image_kw, eye_kw, orb_kw, image_size)
    print(f"Loaded {len(x)} samples")

    x_train, x_val, ye_train, ye_val, yr_train, yr_val = train_test_split(
        x, y_eye, y_ring,
        test_size=val_split,
        random_state=seed,
        shuffle=True,
    )
    print(f"Train: {len(x_train)}  Val: {len(x_val)}")

    # ── DataLoader ──
    aug = cfg.get("augmentation", {})
    aug_cfg = {
        "augmentation": {
            "mean": aug.get("mean", [0.5, 0.5, 0.5]),
            "std":  aug.get("std", [0.5, 0.5, 0.5]),
            "horizontal_flip_p": aug.get("horizontal_flip_p", 0.5),
            "random_rotate90_p": aug.get("random_rotate90_p", 0.5),
            "affine": aug.get("affine", {
                "scale": [0.7, 1.0],
                "rotate": [-30, 30],
                "translate_percent": [0.05, 0.05],
                "p": 0.5,
            }),
        },
        "training": {"num_workers": num_workers},
    }
    train_transform, val_transform = build_transforms(aug_cfg)

    train_ds = SegDataset(x_train, ye_train, yr_train, transform=train_transform)
    val_ds   = SegDataset(x_val,   ye_val,   yr_val,   transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    # ── 加载模型 ──
    print(f"\nLoading checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    # 从 config 构建模型
    model_cfg = {
        "in_channels": _get_nested(cfg, "model.in_channels", 3),
        "num_classes": _get_nested(cfg, "model.num_classes", 2),
        "channels": _get_nested(cfg, "model.channels", [8, 16, 32, 64]),
        "init_bias": _get_nested(cfg, "model.init_bias", -2.0),
    }
    # 检测 variant
    state_dict = ckpt.get("model_state_dict", ckpt)
    if any("ds_head" in k for k in state_dict.keys()):
        model_cfg["variant"] = "deep_sup"
    elif any("attn" in k for k in state_dict.keys()):
        model_cfg["variant"] = "attention"
    else:
        model_cfg["variant"] = _get_nested(cfg, "model.variant", "standard")

    model = build_model({"model": model_cfg})
    model.load_state_dict(state_dict)
    model.to(device)
    print(f"Model: channels={model_cfg['channels']}, variant={model_cfg['variant']}")
    print("Weights loaded successfully")

    # ── 训练 ──
    criterion = build_criterion(loss_type)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\nFine-tuning for {num_epochs} epochs (loss={loss_type}, lr={lr})...")
    print(f"{'epoch':>6}  {'loss':>10}  {'dice_eye':>9}  {'dice_orb':>9}  {'dice_avg':>9}")

    best_dice_avg, best_epoch, history = -1.0, 0, []
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        print(f"{epoch:>6}  {train_loss:>10.4f}  {val_metrics['dice_eye']:>9.4f}  "
              f"{val_metrics['dice_orb']:>9.4f}  {val_metrics['dice_avg']:>9.4f}")

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["dice_avg"] > best_dice_avg:
            best_dice_avg = val_metrics["dice_avg"]
            best_epoch = epoch
            best_path = os.path.join(output_dir, "checkpoints", "best.pth")
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, best_path)
            print(f"  -> New best! Dice Avg = {best_dice_avg:.4f}")

    t_elapsed = time.time() - t_start

    # ── 保存 ──
    final_path = os.path.join(output_dir, "checkpoints", "final.pth")
    torch.save({"epoch": num_epochs, "model_state_dict": model.state_dict()}, final_path)

    # ── 报告 ──
    report = {
        "output_dir": output_dir,
        "source_exp": args.exp_dir,
        "checkpoint": checkpoint,
        "data_dir": data_dir,
        "n_train": len(x_train),
        "n_val": len(x_val),
        "epochs": num_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "loss": loss_type,
        "best_epoch": best_epoch,
        "best_dice_avg": best_dice_avg,
        "best_dice_eye": history[best_epoch - 1]["dice_eye"],
        "best_dice_orb": history[best_epoch - 1]["dice_orb"],
        "time_elapsed_s": round(t_elapsed, 1),
        "history": history,
    }

    report_path = os.path.join(output_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*50}")
    print(f"Fine-tuning complete!")
    print(f"  Source: {args.exp_dir or checkpoint}")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Best Dice Eye: {report['best_dice_eye']:.4f}")
    print(f"  Best Dice Orb: {report['best_dice_orb']:.4f}")
    print(f"  Best Dice Avg: {best_dice_avg:.4f}")
    print(f"  Time: {t_elapsed:.1f}s")
    print(f"  Output: {output_dir}")


if __name__ == "__main__":
    main()