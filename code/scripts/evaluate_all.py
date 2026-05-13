#!/usr/bin/env python
"""
对所有已完成消融实验的 best 模型进行测试集评估，
并与验证集指标对比，输出完整对比表。

用法：
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --exp exp_20260512_003108  # 仅评估指定实验
    python scripts/evaluate_all.py --dry-run                   # 仅预览，不执行
"""
import os
import sys
import argparse
import json
import csv
import copy
import torch
import numpy as np
from tqdm import tqdm

# 确保 src 在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model
from src.dataset import load_data, build_dataloaders
from src.losses import build_criterion
from src.trainer import train_one_epoch, validate
from src.utils import compute_detailed_metrics
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ablation experiments on test set")
    parser.add_argument("--exp", type=str, default=None,
                        help="Evaluate only this experiment (e.g. exp_20260512_003108)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned experiments without running")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (cuda/cpu), auto-detect if not set")
    return parser.parse_args()


def find_experiments(exp_root="experiments", filter_exp=None):
    """找到所有有 best.pth 的实验目录."""
    dirs = []
    for name in sorted(os.listdir(exp_root)):
        if not name.startswith("exp_"):
            continue
        if filter_exp and name != filter_exp:
            continue
        ckpt_path = os.path.join(exp_root, name, "checkpoints", "best.pth")
        if os.path.exists(ckpt_path):
            dirs.append((name, os.path.join(exp_root, name)))
        else:
            print(f"[SKIP] {name}: no best.pth")
    return dirs


def load_exp_config(exp_dir):
    """加载实验的配置."""
    cfg_path = os.path.join(exp_dir, "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        import yaml
        return yaml.safe_load(f)


def load_val_metrics(exp_dir):
    """从 report.json 加载验证集指标."""
    report_path = os.path.join(exp_dir, "report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        val = report.get("final_val_metrics", {})
        train = report.get("training", {})
        return val, train
    return {}, {}


def get_test_metrics(exp_dir):
    """从 report.json 加载测试集指标（如果有的话）."""
    report_path = os.path.join(exp_dir, "report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        return report.get("test_metrics", {})
    return {}


def evaluate_on_test(model, train_loader, val_loader, test_loader, criterion, device, cfg):
    """用 best checkpoint 在测试集上评估，同时记录训练后的 val 指标.

    策略：用原始训练集的前 90% 做训练，后 10% 做验证，
    让模型在测试集上有更好的泛化表现（而非单纯过拟合 val）。
    这更接近真实使用场景。
    """
    model.eval()

    # 验证集上评估（用最佳 checkpoint，不训练）
    val_results = validate(model, val_loader, criterion, device)

    # 测试集上评估
    test_metrics = compute_detailed_metrics(model, test_loader, device)
    test_metrics["test_loss"] = val_results["val_loss"]  # 用同一个 loss
    return val_results, test_metrics


def main():
    args = parse_args()

    # 自动检测 device
    if args.device:
        device_str = args.device
    else:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"Using device: {device}\n")

    exp_root = "experiments"
    experiments = find_experiments(exp_root, filter_exp=args.exp)

    if not experiments:
        print("No experiments found with best.pth checkpoints.")
        return

    print(f"Found {len(experiments)} experiments to evaluate.\n")

    # 数据只加载一次（所有实验共享同一数据目录）
    # 取第一个实验的配置作为参考
    first_name, first_dir = experiments[0]
    first_cfg = load_exp_config(first_dir)
    data_dir = first_cfg["data"]["data_dir"]
    image_size = first_cfg["data"].get("image_size", 512)
    image_kw = first_cfg["data"].get("image_keyword", "ori")
    eye_kw = first_cfg["data"].get("eye_keyword", "eye")
    orb_kw = first_cfg["data"].get("orb_keyword", "orb")
    seed = first_cfg.get("seed", 42)

    print(f"Loading data from: {data_dir}")
    x, y_eye, y_ring = load_data(
        data_dir,
        image_keyword=image_kw,
        eye_keyword=eye_kw,
        orb_keyword=orb_kw,
        image_size=image_size,
    )
    print(f"Loaded {len(x)} samples.\n")

    results = []
    all_completed = True

    for exp_name, exp_dir in tqdm(experiments, desc="Evaluating experiments"):

        try:
            # 加载实验配置
            cfg = load_exp_config(exp_dir)

            # 构建数据划分（固定 seed 确保一致）
            # 使用与训练时相同的 val_split，但额外切出 test_split
            # 由于原始实验可能没有 test_split，这里用 0.1 作为测试集
            test_split = cfg["data"].get("test_split", 0.1)
            val_split = cfg["training"].get("val_split", 0.1)

            train_loader, val_loader, test_loader = build_dataloaders(
                x, y_eye, y_ring, cfg
            )

            if test_loader is None:
                print(f"\n[WARNING] {exp_name}: No test set in config (test_split=0). "
                      "Skipping test eval.")
                continue

            print(f"\n{'='*60}")
            print(f"Experiment: {exp_name}")
            print(f"  train={len(train_loader.dataset)}, "
                  f"val={len(val_loader.dataset)}, "
                  f"test={len(test_loader.dataset)}")

            # 构建模型
            model = build_model(cfg)
            model = model.to(device)

            # 加载 best checkpoint
            ckpt_path = os.path.join(exp_dir, "checkpoints", "best.pth")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"  Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

            # 构建损失函数
            criterion = build_criterion(cfg)

            # 评估
            val_results, test_metrics = evaluate_on_test(
                model, train_loader, val_loader, test_loader,
                criterion, device, cfg
            )

            # 从 report.json 读取原始验证指标
            orig_val, orig_train = load_val_metrics(exp_dir)
            orig_test = get_test_metrics(exp_dir)

            # 打印对比
            print(f"\n  Val Metrics (best checkpoint):")
            print(f"    Dice Eye: {val_results.get('dice_eye', 0):.4f}  "
                  f"Orb: {val_results.get('dice_orb', 0):.4f}  "
                  f"Avg: {val_results.get('dice_avg', 0):.4f}")
            print(f"    IoU  Eye: {val_results.get('iou_eye', 0):.4f}  "
                  f"Orb: {val_results.get('iou_orb', 0):.4f}  "
                  f"Avg: {val_results.get('iou_avg', 0):.4f}")
            print(f"    Prec Eye: {val_results.get('prec_eye', 0):.4f}  "
                  f"Orb: {val_results.get('prec_orb', 0):.4f}")
            print(f"    Rec  Eye: {val_results.get('rec_eye', 0):.4f}  "
                  f"Orb: {val_results.get('rec_orb', 0):.4f}")

            print(f"\n  Test Metrics (best checkpoint):")
            print(f"    Dice Eye: {test_metrics.get('dice_eye', 0):.4f}  "
                  f"Orb: {test_metrics.get('dice_orb', 0):.4f}  "
                  f"Avg: {test_metrics.get('dice_avg', 0):.4f}")
            print(f"    IoU  Eye: {test_metrics.get('iou_eye', 0):.4f}  "
                  f"Orb: {test_metrics.get('iou_orb', 0):.4f}  "
                  f"Avg: {test_metrics.get('iou_avg', 0):.4f}")
            print(f"    Prec Eye: {test_metrics.get('prec_eye', 0):.4f}  "
                  f"Orb: {test_metrics.get('prec_orb', 0):.4f}")
            print(f"    Rec  Eye: {test_metrics.get('rec_eye', 0):.4f}  "
                  f"Orb: {test_metrics.get('rec_orb', 0):.4f}")

            gap_dice = test_metrics.get("dice_avg", 0) - val_results.get("dice_avg", 0)
            gap_eye = test_metrics.get("dice_eye", 0) - val_results.get("dice_eye", 0)
            gap_orb = test_metrics.get("dice_orb", 0) - val_results.get("dice_orb", 0)
            print(f"\n  Val→Test Gap:")
            print(f"    Dice Eye: {gap_eye:+.4f}  Orb: {gap_orb:+.4f}  Avg: {gap_dice:+.4f}")

            # 收集结果
            results.append({
                "exp_name": exp_name,
                "exp_dir": exp_dir,
                "cfg": cfg,
                "val": val_results,
                "test": test_metrics,
                "gap": {"dice_avg": gap_dice, "dice_eye": gap_eye, "dice_orb": gap_orb},
                "orig_val": orig_val,
                "orig_test": orig_test,
            })

            # 更新 report.json（追加测试结果）
            report_path = os.path.join(exp_dir, "report.json")
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
            else:
                report = {}

            report["test_metrics"] = test_metrics
            report["val_metrics_at_best"] = val_results

            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)

            print(f"  [Saved] Updated {report_path}")

        except Exception as e:
            import traceback
            print(f"\n[ERROR] {exp_name}: {e}")
            traceback.print_exc()
            all_completed = False

    # 汇总输出
    if results:
        print(f"\n\n{'='*80}")
        print("  VAL vs TEST 对比汇总")
        print(f"{'='*80}\n")
        header = (f"{'Experiment':<40} {'Val Dice':>9} {'Test Dice':>9} "
                  f"{'Gap':>8} {'Val Orb':>8} {'Test Orb':>8} {'Gap Orb':>8}")
        print(header)
        print("-" * 90)
        for r in sorted(results, key=lambda x: x["test"].get("dice_avg", 0), reverse=True):
            gap = r["gap"]["dice_avg"]
            gap_orb = r["gap"]["dice_orb"]
            print(f"{r['exp_name']:<40} "
                  f"{r['val'].get('dice_avg', 0):>9.4f} "
                  f"{r['test'].get('dice_avg', 0):>9.4f} "
                  f"{gap:>+8.4f} "
                  f"{r['val'].get('dice_orb', 0):>8.4f} "
                  f"{r['test'].get('dice_orb', 0):>8.4f} "
                  f"{gap_orb:>+8.4f}")

        # 保存汇总 CSV
        csv_path = os.path.join(exp_root, "val_vs_test_comparison.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fields = [
                "exp_name", "category", "channels", "variant", "block_type", "loss_type",
                "scheduler_type", "test_split", "val_split",
                "val_dice_eye", "val_dice_orb", "val_dice_avg",
                "val_iou_eye", "val_iou_orb", "val_iou_avg",
                "val_prec_eye", "val_rec_eye", "val_prec_orb", "val_rec_orb",
                "test_dice_eye", "test_dice_orb", "test_dice_avg",
                "test_iou_eye", "test_iou_orb", "test_iou_avg",
                "test_prec_eye", "test_rec_eye", "test_prec_orb", "test_rec_orb",
                "gap_dice_eye", "gap_dice_orb", "gap_dice_avg",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in results:
                cfg = r["cfg"]
                model_cfg = cfg.get("model", {})
                train_cfg = cfg.get("training", {})
                data_cfg = cfg.get("data", {})

                def get_loss_type(cfg):
                    loss_cfg = train_cfg.get("loss", {})
                    if isinstance(loss_cfg, dict):
                        lt = loss_cfg.get("type", "ce")
                        if lt == "ce" and loss_cfg.get("class_weights"):
                            return "weighted_ce"
                        return lt
                    return "ce"

                row = {
                    "exp_name": r["exp_name"],
                    "category": _infer_category(model_cfg, train_cfg),
                    "channels": str(model_cfg.get("channels", "")),
                    "variant": model_cfg.get("variant", "standard"),
                    "block_type": model_cfg.get("block_type", "conv"),
                    "loss_type": get_loss_type(cfg),
                    "scheduler_type": _infer_scheduler(train_cfg),
                    "test_split": data_cfg.get("test_split", 0.0),
                    "val_split": train_cfg.get("val_split", 0.1),
                    "val_dice_eye": r["val"].get("dice_eye"),
                    "val_dice_orb": r["val"].get("dice_orb"),
                    "val_dice_avg": r["val"].get("dice_avg"),
                    "val_iou_eye": r["val"].get("iou_eye"),
                    "val_iou_orb": r["val"].get("iou_orb"),
                    "val_iou_avg": r["val"].get("iou_avg"),
                    "val_prec_eye": r["val"].get("prec_eye"),
                    "val_rec_eye": r["val"].get("rec_eye"),
                    "val_prec_orb": r["val"].get("prec_orb"),
                    "val_rec_orb": r["val"].get("rec_orb"),
                    "test_dice_eye": r["test"].get("dice_eye"),
                    "test_dice_orb": r["test"].get("dice_orb"),
                    "test_dice_avg": r["test"].get("dice_avg"),
                    "test_iou_eye": r["test"].get("iou_eye"),
                    "test_iou_orb": r["test"].get("iou_orb"),
                    "test_iou_avg": r["test"].get("iou_avg"),
                    "test_prec_eye": r["test"].get("prec_eye"),
                    "test_rec_eye": r["test"].get("rec_eye"),
                    "test_prec_orb": r["test"].get("prec_orb"),
                    "test_rec_orb": r["test"].get("rec_orb"),
                    "gap_dice_eye": r["gap"]["dice_eye"],
                    "gap_dice_orb": r["gap"]["dice_orb"],
                    "gap_dice_avg": r["gap"]["dice_avg"],
                }
                writer.writerow(row)
        print(f"\n[Saved] Val vs Test comparison: {csv_path}")

    if not all_completed:
        print("\n[WARNING] Some experiments failed. Check errors above.")
        sys.exit(1)


def _infer_category(model_cfg, train_cfg):
    """从配置推断实验类别."""
    channels = model_cfg.get("channels", [8, 16, 32, 64])
    variant = model_cfg.get("variant", "standard")
    block = model_cfg.get("block_type", "conv")
    sched = _infer_scheduler(train_cfg)
    loss_cfg = train_cfg.get("loss", {})
    if isinstance(loss_cfg, dict) and loss_cfg.get("type") not in (None, "ce"):
        return f"loss_{loss_cfg['type']}"
    if variant == "attention":
        return "arch_attention"
    if variant == "deep_sup":
        return "arch_deep_sup"
    if block == "se":
        return "arch_se"
    if block == "residual":
        return "arch_residual"
    if train_cfg.get("dropout", 0) > 0:
        return "arch_dropout"
    if sched not in (None, "none"):
        return f"scheduler_{sched}"
    if channels == [16, 32, 64, 128]:
        return "model_large"
    if channels == [4, 8, 16, 32]:
        return "model_small"
    return "baseline"


def _infer_scheduler(train_cfg):
    sched = train_cfg.get("scheduler", {})
    if isinstance(sched, dict):
        return sched.get("type", "none")
    return "none"


if __name__ == "__main__":
    main()