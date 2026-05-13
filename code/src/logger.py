"""
Experiment logging: CSV metrics, JSON metrics, TensorBoard, config snapshots,
training curve plots, and final test report.
"""
import os
import csv
import json
import yaml
import numpy as np
import torch
from datetime import datetime


class ExperimentLogger:
    """Tracks a single experiment: metrics, plots, and reports."""

    def __init__(self, cfg, exp_root="experiments", exp_name=None, resume=False):
        self.cfg = cfg
        log_cfg = cfg.get("logging", {})
        self.exp_root = log_cfg.get("exp_root", exp_root)

        if exp_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = f"exp_{timestamp}"

        self.exp_dir = os.path.join(self.exp_root, exp_name)
        self._init_dirs(resume)

        # --- CSV metrics log ---
        self.csv_path = os.path.join(self.exp_dir, "metrics.csv")
        self._csv_file = None
        self._csv_writer = None
        self._csv_header_written = False

        # --- JSON metrics log (detailed, structured) ---
        self.json_path = os.path.join(self.exp_dir, "metrics.json")
        self._json_records = []

        # --- TensorBoard (optional) ---
        self.writer = None
        self._best_epoch = 0
        self._best_dice_avg = -1.0
        self._best_epoch_metrics = {}
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=os.path.join(self.exp_dir, "tensorboard"))
        except (ImportError, ModuleNotFoundError):
            print("[Logger] TensorBoard not available — logging to CSV/JSON only.")

        # --- Save config snapshot ---
        if not resume:
            self._save_config()

        print(f"[Experiment] {exp_name}  ->  {self.exp_dir}")

    def _init_dirs(self, resume):
        if not resume:
            os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, "checkpoints"), exist_ok=True)

    def _save_config(self):
        cfg_path = os.path.join(self.exp_dir, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(self.cfg, f, default_flow_style=False, allow_unicode=True)

    def _open_csv(self):
        if self._csv_file is None:
            self._csv_file = open(self.csv_path, "a", newline="")
            self._csv_writer = csv.writer(self._csv_file)

    def log_metrics(self, metrics, step):
        """Log scalar metrics to CSV, JSON, and TensorBoard.

        Args:
            metrics: dict of {name: float}
            step: global step (epoch number)
        """
        # --- Filter scalars (exclude per-sample arrays) ---
        scalars = {}
        for k, v in metrics.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple, np.ndarray)):
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            scalars[k] = v

        # --- CSV ---
        self._open_csv()
        if not self._csv_header_written:
            row = ["epoch"] + sorted(scalars.keys())
            self._csv_writer.writerow(row)
            self._csv_header_written = True
        row = [step] + [scalars.get(k, None) for k in sorted(scalars.keys())]
        self._csv_writer.writerow(row)
        self._csv_file.flush()

        # --- JSON (structured, includes per-sample stats) ---
        record = {"epoch": step}
        for k, v in metrics.items():
            if v is None:
                record[k] = None
            elif isinstance(v, np.ndarray):
                record[k] = {
                    "mean": float(np.nanmean(v)),
                    "std": float(np.nanstd(v)),
                    "min": float(np.nanmin(v)),
                    "max": float(np.nanmax(v)),
                    "count": len(v),
                }
            elif isinstance(v, (list, tuple)):
                arr = np.array([x for x in v if not np.isnan(x)])
                if len(arr) > 0:
                    record[k] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "count": len(arr),
                    }
                else:
                    record[k] = None
            elif isinstance(v, float) and np.isnan(v):
                record[k] = None
            else:
                record[k] = v
        self._json_records.append(record)

        # --- TensorBoard ---
        if self.writer is not None:
            for k, v in scalars.items():
                if v is None:
                    continue
                if isinstance(v, float) and np.isnan(v):
                    continue
                self.writer.add_scalar(k, v, step)

        # Track best epoch (for dice_avg)
        cur_dice = scalars.get("dice_avg")
        if cur_dice is not None and cur_dice > self._best_dice_avg:
            self._best_dice_avg = cur_dice
            self._best_epoch = step
            self._best_epoch_metrics = {k: v for k, v in scalars.items()}

    def save_checkpoint(self, model, optimizer, epoch, name="best"):
        """Save a model checkpoint."""
        path = os.path.join(self.exp_dir, "checkpoints", f"{name}.pth")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            path,
        )
        return path

    def save_plots(self):
        """Generate training curve plots (loss, Dice, IoU, Precision, Recall)."""
        # Collect metrics by category
        categories = {
            "Loss": ["train_loss", "val_loss"],
            "Dice": ["dice_eye", "dice_orb", "dice_avg"],
            "IoU": ["iou_eye", "iou_orb", "iou_avg"],
            "Precision": ["prec_eye", "prec_orb"],
            "Recall": ["rec_eye", "rec_orb"],
        }

        # Extract epoch -> value arrays from JSON records
        epochs = [r["epoch"] for r in self._json_records]
        series = {}
        for key in sum(categories.values(), []):
            vals = []
            for r in self._json_records:
                v = r.get(key)
                if isinstance(v, dict):
                    vals.append(v.get("mean"))
                else:
                    vals.append(v)
            series[key] = vals

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except (ImportError, ModuleNotFoundError):
            return  # matplotlib not available, skip plots

        for cat_name, keys in categories.items():
            fig, ax = plt.subplots(figsize=(10, 5))
            for key in keys:
                vals = series.get(key, [])
                if vals and any(v is not None for v in vals):
                    ax.plot(epochs, vals, marker=".", label=key, linewidth=1)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(cat_name)
            ax.set_title(f"{cat_name} Curves")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(
                os.path.join(self.exp_dir, f"curve_{cat_name.lower()}.png"),
                dpi=150,
            )
            plt.close(fig)

        print(f"[Logger] Training curves saved to {self.exp_dir}/curve_*.png")

    def save_report(self, test_metrics=None, train_info=None):
        """Write a comprehensive final report.

        Args:
            test_metrics: dict from test_model() or None
            train_info: dict with keys like best_dice_avg, stopped_early, time_elapsed
        """
        report = {
            "experiment_dir": self.exp_dir,
            "timestamp": datetime.now().isoformat(),
            "config_summary": {
                "model": self.cfg.get("model", {}),
                "training": {
                    k: v for k, v in self.cfg.get("training", {}).items()
                    if k not in ("pretrained_path",)
                },
                "augmentation": self.cfg.get("augmentation", {}),
            },
            "training": train_info or {},
            "final_val_metrics": {},
            "test_metrics": {},
        }

        # Extract best validation metrics (recorded during training)
        report["best_epoch"] = self._best_epoch
        report["final_val_metrics"] = self._best_epoch_metrics.copy()

        # Test metrics
        if test_metrics:
            for k, v in test_metrics.items():
                if v is None:
                    report["test_metrics"][k] = None
                elif isinstance(v, np.ndarray):
                    report["test_metrics"][k] = {
                        "mean": float(np.nanmean(v)),
                        "std": float(np.nanstd(v)),
                        "min": float(np.nanmin(v)),
                        "max": float(np.nanmax(v)),
                    }
                elif isinstance(v, float) and np.isnan(v):
                    report["test_metrics"][k] = None
                else:
                    report["test_metrics"][k] = v

        # Per-epoch history summary (just epoch-level scalars, no per-sample arrays)
        report["history"] = [
            {k: v for k, v in r.items()
             if not isinstance(v, dict) or "mean" in (v if isinstance(v, dict) else {})}
            for r in self._json_records
        ]

        # Write report
        report_path = os.path.join(self.exp_dir, "report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        print(f"[Logger] Report saved to {report_path}")

        # Also write a readable text summary
        txt_path = os.path.join(self.exp_dir, "summary.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("  Training Summary\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Experiment:  {self.exp_dir}\n")
            if train_info:
                f.write(f"Best Val Dice Avg: {train_info.get('best_dice_avg', 'N/A')}\n")
                f.write(f"Early Stop:        {train_info.get('stopped_early', 'N/A')}\n")
                f.write(f"Time Elapsed:      {train_info.get('time_elapsed', 'N/A')}\n")
            f.write("\n--- Final Validation Metrics ---\n")
            for k, v in report["final_val_metrics"].items():
                f.write(f"  {k:20s}: {v}\n")
            if test_metrics:
                f.write("\n--- Test Set Metrics ---\n")
                for k, v in report["test_metrics"].items():
                    if not k.endswith("_per_sample"):
                        f.write(f"  {k:20s}: {v}\n")

        return report_path

    def close(self):
        """Flush all logs and close writers."""
        # Save JSON metrics
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self._json_records, f, indent=2, ensure_ascii=False, default=str)

        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
        if self.writer is not None:
            self.writer.close()


class ExperimentTracker:
    """Tracks all experiments in a master CSV for easy comparison."""

    def __init__(self, exp_root="experiments"):
        self.tracker_path = os.path.join(exp_root, "_experiments.csv")
        self.exp_root = exp_root

    def record(self, exp_name, config_updates, final_metrics):
        """Record a completed experiment to the master tracker."""
        os.makedirs(self.exp_root, exist_ok=True)
        row = {
            "exp_name": exp_name,
            "timestamp": datetime.now().isoformat(),
            **config_updates,
            **final_metrics,
        }

        file_exists = os.path.exists(self.tracker_path)
        with open(self.tracker_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
