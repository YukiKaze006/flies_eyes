#!/usr/bin/env python
"""
Dual-Head U-Net++ Training Entry Point.

Usage:
    python main.py                          # Uses default.yaml, single fold
    python main.py --config cfg.yaml        # Single fold
    python main.py --config cfg.yaml --k-fold  # K-fold cross-validation

All config keys can be overridden via command-line flags using dot-path notation.
"""
import os
import sys
import argparse
import yaml
import torch
import json
import numpy as np

from src.models import build_model, init_weights
from src.dataset import load_data, build_dataloaders, build_kfold_dataloaders
from src.trainer import train_one_fold, test_model, ensemble_inference
from src.logger import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser(description="Train DualHeadUNetPP")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: config.yaml in script dir)",
    )
    parser.add_argument(
        "--exp-name", type=str, default=None,
        help="Experiment name (overrides config)",
    )
    parser.add_argument(
        "--k-fold", action="store_true",
        help="Enable K-fold cross-validation (number of folds from config)",
    )
    # Common overrides
    parser.add_argument("--data-dir", type=str, default=None, help="Override data.data_dir")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr")
    parser.add_argument("--num-epochs", type=int, default=None, help="Override training.num_epochs")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--mode", type=str, default=None, choices=["scratch", "finetune"],
                        help="Training mode")
    parser.add_argument("--pretrained-path", type=str, default=None,
                        help="Path to pretrained weights for finetuning")
    parser.add_argument("--exp-root", type=str, default=None, help="Override logging.exp_root")
    return parser.parse_args()


def load_config(config_path):
    """Load YAML config. Returns dict."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_cli_overrides(cfg, args):
    """Merge CLI arguments into config dict."""
    overrides = {
        "data.data_dir": args.data_dir,
        "training.batch_size": args.batch_size,
        "training.lr": args.lr,
        "training.num_epochs": args.num_epochs,
        "training.mode": args.mode,
        "training.pretrained_path": args.pretrained_path,
        "device": args.device,
        "seed": args.seed,
        "logging.exp_root": args.exp_root,
        "logging.exp_name": args.exp_name,
    }
    for dotpath, value in overrides.items():
        if value is not None:
            _set_nested(cfg, dotpath, value)
    return cfg


def _set_nested(d, dotpath, value):
    """Set a nested dict value by dot-separated key path."""
    keys = dotpath.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def resolve_device(cfg):
    """Resolve device string."""
    device_str = cfg.get("device")
    if device_str is None or device_str == "cuda":
        if torch.cuda.is_available():
            cfg["device"] = "cuda"
        else:
            cfg["device"] = "cpu"
    return cfg["device"]


def run_single_fold(cfg, device, x, y_eye, y_ring):
    """Run single-fold training (original behavior)."""
    train_loader, val_loader, test_loader = build_dataloaders(x, y_eye, y_ring, cfg)

    train_size = len(train_loader.dataset)
    val_size = len(val_loader.dataset)
    test_size = len(test_loader.dataset) if test_loader else 0
    print(f"Split: train={train_size}  val={val_size}  test={test_size}")

    if cfg.get("training", {}).get("scheduler", {}).get("type") == "onecycle":
        cfg["training"]["scheduler"]["steps_per_epoch"] = len(train_loader)

    model = build_model(cfg)
    bias = cfg["model"].get("init_bias", -2.0)
    init_weights(model, bias_value=bias)

    logger = ExperimentLogger(
        cfg,
        exp_root=cfg["logging"].get("exp_root", "experiments"),
        exp_name=cfg["logging"].get("exp_name"),
    )

    import time as _time
    _t_start = _time.time()
    best_dice, stopped_early, best_epoch = train_one_fold(
        cfg, model, train_loader, val_loader, logger,
    )
    _t_elapsed = _time.time() - _t_start

    train_info = {
        "best_dice_avg": float(best_dice),
        "best_epoch": int(best_epoch),
        "stopped_early": stopped_early,
        "time_elapsed": f"{_t_elapsed:.1f}s",
    }

    test_metrics = None
    if test_loader is not None:
        from src.losses import build_criterion
        criterion = build_criterion(cfg)
        print(f"\n--- Final Test Evaluation ---")
        test_metrics = test_model(model, test_loader, criterion, device)
        print_test_metrics(test_metrics)

    logger.save_plots()
    logger.save_report(test_metrics=test_metrics, train_info=train_info)
    logger.close()

    print(f"\nDone. Best Val Dice Avg: {best_dice:.4f} (epoch {best_epoch})")
    return train_info, test_metrics


def run_kfold(cfg, device, x, y_eye, y_ring, use_kfold):
    """Run K-fold cross-validation with ensemble inference."""
    k_fold = cfg["data"].get("k_fold", 1) if use_kfold else 1

    if k_fold <= 1:
        return run_single_fold(cfg, device, x, y_eye, y_ring)

    test_split = cfg["data"].get("test_split", 0.0)
    if test_split <= 0:
        raise ValueError("K-fold mode requires data.test_split > 0")

    print(f"\n{'='*60}")
    print(f"K-FOLD CROSS-VALIDATION: {k_fold} folds  |  test_split={test_split}")
    print(f"{'='*60}\n")

    fold_results = []
    models = []
    test_loader = None

    for fold_idx in range(k_fold):
        print(f"\n{'='*60}")
        print(f"  Fold {fold_idx + 1}/{k_fold}")
        print(f"{'='*60}")

        train_loader, val_loader, fold_test_loader = build_kfold_dataloaders(
            x, y_eye, y_ring, cfg, fold_index=fold_idx,
        )
        if fold_test_loader is not None and test_loader is None:
            test_loader = fold_test_loader

        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)
        print(f"  Train: {train_size}  Val: {val_size}")

        if cfg.get("training", {}).get("scheduler", {}).get("type") == "onecycle":
            cfg["training"]["scheduler"]["steps_per_epoch"] = len(train_loader)

        model = build_model(cfg)
        bias = cfg["model"].get("init_bias", -2.0)
        init_weights(model, bias_value=bias)

        fold_exp_name = f"{cfg['logging'].get('exp_name', 'exp')}_fold{fold_idx}"
        logger = ExperimentLogger(
            cfg,
            exp_root=cfg["logging"].get("exp_root", "experiments"),
            exp_name=fold_exp_name,
        )

        import time as _time
        _t_start = _time.time()
        best_dice, stopped_early, best_epoch = train_one_fold(
            cfg, model, train_loader, val_loader, logger,
        )
        _t_elapsed = _time.time() - _t_start

        fold_results.append({
            "fold": fold_idx,
            "best_dice_avg": float(best_dice),
            "best_epoch": int(best_epoch),
            "stopped_early": stopped_early,
            "time_elapsed": f"{_t_elapsed:.1f}s",
        })

        logger.save_plots()
        logger.save_report(train_info=fold_results[-1])
        logger.close()

        best_ckpt_path = os.path.join(
            logger.exp_dir, "checkpoints", "best.pth",
        )
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        models.append(model)

        print(f"  Fold {fold_idx + 1}: Best Dice = {best_dice:.4f}  "
              f"Epoch {best_epoch}  Time {_t_elapsed:.0f}s")

        del logger

    # --- Ensemble inference on test set ---
    print(f"\n{'='*60}")
    print(f"  ENSEMBLE INFERENCE ({len(models)} models)")
    print(f"{'='*60}")

    ensemble_metrics = ensemble_inference(models, test_loader, device)

    print(f"\n  Ensemble Test Metrics:")
    print(f"    Dice Eye:   {ensemble_metrics['dice_eye']:.4f}")
    print(f"    Dice Orb:   {ensemble_metrics['dice_orb']:.4f}")
    print(f"    Dice Avg:   {ensemble_metrics['dice_avg']:.4f}")
    print(f"    IoU Avg:    {ensemble_metrics['iou_avg']:.4f}")
    print(f"    Precision:  Eye={ensemble_metrics['prec_eye']:.4f}  Orb={ensemble_metrics['prec_orb']:.4f}")
    print(f"    Recall:     Eye={ensemble_metrics['rec_eye']:.4f}  Orb={ensemble_metrics['rec_orb']:.4f}")

    # --- Save master report ---
    master_exp_name = cfg["logging"].get("exp_name") or "kfold_master"
    master_exp_dir = os.path.join(cfg["logging"].get("exp_root", "experiments"), master_exp_name)
    os.makedirs(master_exp_dir, exist_ok=True)

    report = {
        "experiment_dir": master_exp_dir,
        "mode": "k_fold",
        "k_fold": k_fold,
        "test_split": test_split,
        "fold_results": fold_results,
        "fold_best_dice_avg": [r["best_dice_avg"] for r in fold_results],
        "fold_best_epochs": [r["best_epoch"] for r in fold_results],
        "cv_mean": float(np.mean([r["best_dice_avg"] for r in fold_results])),
        "cv_std": float(np.std([r["best_dice_avg"] for r in fold_results])),
        "ensemble_test_metrics": ensemble_metrics,
        "num_models": len(models),
    }

    report_path = os.path.join(master_exp_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  [Saved] Master report: {report_path}")

    # Print summary
    print(f"\n  Fold Summary:")
    for r in fold_results:
        print(f"    Fold {r['fold']+1}: Dice={r['best_dice_avg']:.4f}  "
              f"Epoch={r['best_epoch']}  Time={r['time_elapsed']}")
    print(f"    CV Mean: {report['cv_mean']:.4f}  ± {report['cv_std']:.4f}")
    print(f"\n  Done. Ensemble Test Dice Avg: {ensemble_metrics['dice_avg']:.4f}")

    return report, ensemble_metrics


def print_test_metrics(metrics):
    print("Test Set Results:")
    print(f"  Test Loss:      {metrics.get('test_loss', 0):.4f}")
    print(f"  Dice Eye:       {metrics.get('dice_eye', 0):.4f}")
    print(f"  Dice Orb:       {metrics.get('dice_orb', 0):.4f}")
    print(f"  Dice Avg:       {metrics.get('dice_avg', 0):.4f}")
    print(f"  IoU Eye:        {metrics.get('iou_eye', 0):.4f}")
    print(f"  IoU Orb:        {metrics.get('iou_orb', 0):.4f}")
    print(f"  IoU Avg:        {metrics.get('iou_avg', 0):.4f}")
    print(f"  Precision Eye:  {metrics.get('prec_eye', 0):.4f}")
    print(f"  Recall Eye:     {metrics.get('rec_eye', 0):.4f}")
    print(f"  Precision Orb:  {metrics.get('prec_orb', 0):.4f}")
    print(f"  Recall Orb:     {metrics.get('rec_orb', 0):.4f}")


def main():
    args = parse_args()

    # Resolve config path
    if args.config is None:
        config_path = os.path.join(os.path.dirname(__file__), "configs", "default.yaml")
    else:
        config_path = args.config

    if not os.path.exists(config_path):
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    cfg = load_config(config_path)
    cfg = merge_cli_overrides(cfg, args)
    device = resolve_device(cfg)

    # Set seed
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    print("=" * 60)
    print("Configuration:")
    print("-" * 60)
    yaml.dump(cfg, sys.stdout, default_flow_style=False)
    print("=" * 60)

    # --- Load data ---
    data_dir_raw = cfg["data"]["data_dir"]
    # Resolve relative path w.r.t. the script directory (not cwd)
    if not os.path.isabs(data_dir_raw):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.normpath(os.path.join(script_dir, data_dir_raw))
    else:
        data_dir = data_dir_raw
    print(f"\nLoading data from: {data_dir}")

    x, y_eye, y_ring = load_data(
        data_dir,
        image_keyword=cfg["data"].get("image_keyword", "ori"),
        eye_keyword=cfg["data"].get("eye_keyword", "eye"),
        orb_keyword=cfg["data"].get("orb_keyword", "orb"),
        image_size=cfg["data"].get("image_size", 512),
    )
    print(f"Loaded {len(x)} samples. Image shape: {x.shape}")

    # --- Run (K-fold or single) ---
    use_kfold = args.k_fold or (cfg["data"].get("k_fold", 1) > 1)

    if use_kfold:
        run_kfold(cfg, device, x, y_eye, y_ring, use_kfold)
    else:
        run_single_fold(cfg, device, x, y_eye, y_ring)


if __name__ == "__main__":
    main()