#!/usr/bin/env python
"""
Hyperparameter sweep: runs multiple experiments sequentially with grid search.

Usage:
    python sweep.py                          # Uses sweep config built into this script
    python sweep.py --sweep sweep_config.yaml # Custom sweep definition

Each experiment is a separate run with its own experiment folder under experiments/.
A master CSV (_experiments.csv) tracks all runs for comparison.
"""
import os
import sys
import argparse
import itertools
import copy
import subprocess
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter Sweep Runner")
    parser.add_argument(
        "--sweep", type=str, default=None,
        help="Path to sweep YAML config file",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print scheduled experiments without running them",
    )
    return parser.parse_args()


def _set_nested(d, dotpath, value):
    keys = dotpath.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def generate_experiments(sweep_cfg, base_cfg):
    """Generate a list of (exp_name, cfg) pairs from sweep config."""
    param_grid = sweep_cfg.get("parameters", {})
    fixed = sweep_cfg.get("fixed_overrides", {})

    # Build combinatorics from parameter grid
    if not param_grid:
        # Single run with just fixed overrides
        return [("sweep_001", fixed)]

    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]

    experiments = []
    for idx, combo in enumerate(itertools.product(*values)):
        cfg = copy.deepcopy(base_cfg)
        overrides = dict(zip(keys, combo), **fixed)
        for dotpath, value in overrides.items():
            _set_nested(cfg, dotpath, value)

        exp_name = f"sweep_{idx:03d}"
        experiments.append((exp_name, cfg))

    return experiments


def run_experiment(exp_name, cfg, dry_run=False):
    """Launch main.py as a subprocess with overrides."""
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Write a temp config for this experiment
    temp_dir = cfg["logging"].get("exp_root", "experiments")
    os.makedirs(os.path.join(root_dir, temp_dir), exist_ok=True)

    temp_cfg_path = os.path.join(root_dir, temp_dir, f"_tmp_{exp_name}.yaml")
    with open(temp_cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    cmd = [
        sys.executable, "main.py",
        "--config", temp_cfg_path,
        "--exp-name", exp_name,
    ]

    print(f"\n{'=' * 60}")
    print(f"Running: {exp_name}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 60}")

    if dry_run:
        print("[DRY RUN] Would execute above command")
        return 0

    result = subprocess.run(cmd, cwd=root_dir)
    return result.returncode


def main():
    args = parse_args()

    # Resolve paths relative to the training/ root directory
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load base config from configs/
    base_config = os.path.join(root_dir, "configs", "default.yaml")
    with open(base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # Load or use default sweep config (look in configs/ first)
    if args.sweep:
        sweep_path = args.sweep
    else:
        sweep_path = os.path.join(root_dir, "configs", "sweep_example.yaml")

    if os.path.exists(sweep_path):
        with open(sweep_path, "r", encoding="utf-8") as f:
            sweep_cfg = yaml.safe_load(f)
    else:
        sweep_cfg = {
            "parameters": {
                "training.lr": [1e-3, 1e-4, 1e-5],
                "model.channels": [
                    [8, 16, 32, 64],
                    [16, 32, 64, 128],
                ],
            },
            "fixed_overrides": {"training.num_epochs": 100},
        }

    experiments = generate_experiments(sweep_cfg, base_cfg)

    print(f"Scheduled {len(experiments)} experiments:")
    for name, _ in experiments:
        print(f"  - {name}")
    print()

    if args.dry_run:
        print("[DRY RUN MODE] No experiments will be executed.")

    for exp_name, exp_cfg in experiments:
        ret = run_experiment(exp_name, exp_cfg, dry_run=args.dry_run)
        if ret != 0:
            print(f"WARNING: {exp_name} exited with code {ret}")


if __name__ == "__main__":
    main()
