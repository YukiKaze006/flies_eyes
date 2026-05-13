#!/usr/bin/env python
"""
Dual-Head U-Net++ Inference Script.

Performs inference on a directory of images using a trained model checkpoint,
saves overlay visualizations, and optionally runs ensemble inference.

Usage:
    # Single model
    python inference.py --checkpoint experiments/exp_*/checkpoints/best.pth \
                        --input-dir /path/to/images \
                        --output-dir /path/to/output

    # Ensemble (multiple models)
    python inference.py --checkpoint exp1/checkpoints/best.pth \
                        --checkpoint exp2/checkpoints/best.pth \
                        --input-dir /path/to/images \
                        --output-dir /path/to/output

    # Override model config from a YAML
    python inference.py --checkpoint best.pth --config configs/ablation_dice_cosine.yaml \
                        --input-dir imgs/ --output-dir results/
"""
import os
import sys
import argparse
import json

import numpy as np
import cv2
import torch
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from src.models import build_model, init_weights
from src.dataset import build_transforms


# ─── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="DualHeadUNet++ Inference")
    parser.add_argument(
        "--checkpoint", "-c", type=str, action="append", default=[],
        help="Path to model checkpoint (.pth). May be specified multiple times for ensemble.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config (used to build model architecture).",
    )
    parser.add_argument(
        "--input-dir", "-i", type=str, required=True,
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, required=True,
        help="Directory to save outputs.",
    )
    parser.add_argument(
        "--image-size", type=int, default=512,
        help="Inference resolution (default: 512).",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: cuda / cpu (default: auto).",
    )
    parser.add_argument(
        "--overlay-alpha", type=float, default=0.5,
        help="Overlay blend alpha (default: 0.5).",
    )
    parser.add_argument(
        "--save-masks", action="store_true",
        help="Also save individual eye/orbit masks as PNG.",
    )
    parser.add_argument(
        "--csv-name", type=str, default="eye_ring_stats.csv",
        help="Output CSV filename (default: eye_ring_stats.csv).",
    )
    return parser.parse_args()


# ─── Model loading ─────────────────────────────────────────────────────────────

def load_model_from_checkpoint(checkpoint_path, cfg=None, device="cuda"):
    """Load a DualHeadUNetPP model from a checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"]

    # Infer config from checkpoint keys if not provided
    if cfg is None:
        cfg = _infer_config_from_state_dict(state_dict)

    model = build_model(cfg)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _infer_config_from_state_dict(state_dict):
    """Infer model config from checkpoint state_dict keys."""
    cfg = {
        "model": {
            "in_channels": 3,
            "num_classes": 2,
            "channels": [8, 16, 32, 64],
            "variant": "standard",
        }
    }
    # Detect deep_sup from key names
    if any("ds_head" in k for k in state_dict.keys()):
        cfg["model"]["variant"] = "deep_sup"
    # Detect attention from key names
    elif any("attn" in k for k in state_dict.keys()):
        cfg["model"]["variant"] = "attention"
    # Detect SE blocks
    elif any("se.se" in k or ".se." in k for k in state_dict.keys()):
        cfg["model"]["block_type"] = "se"
    # Detect residual blocks
    elif any("skip.0" in k or "conv.0.block.0" in k for k in state_dict.keys()):
        cfg["model"]["block_type"] = "residual"
    return cfg


def load_config_from_yaml(path):
    """Load config dict from YAML."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── Inference transforms ──────────────────────────────────────────────────────

def build_inference_transform(image_size=512, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    """Build a deterministic transform for inference (normalize + ToTensor)."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A.Compose(
        [A.Normalize(mean=mean, std=std), ToTensorV2()],
        additional_targets={"mask_eye": "mask", "mask_orb": "mask"},
    )


# ─── Overlay ───────────────────────────────────────────────────────────────────

def overlay_two_masks(img, eye_mask, ring_mask,
                     eye_color=(0, 0, 1), ring_color=(0, 1, 0), alpha=0.5):
    """Overlay eye and ring masks on an image.

    Args:
        img:        (H, W, 3) float [0, 1]
        eye_mask:   (H, W) 0/1
        ring_mask:  (H, W) 0/1
    Returns:
        overlay:    (H, W, 3) float [0, 1]
    """
    overlay = img.copy()
    eye_color  = np.array(eye_color).reshape(1, 1, 3)
    ring_color = np.array(ring_color).reshape(1, 1, 3)

    # Ring first (outer layer)
    overlay[ring_mask == 1] = (
        (1 - alpha) * overlay[ring_mask == 1] + alpha * ring_color
    )
    # Eye second (inner layer, drawn on top)
    overlay[eye_mask == 1] = (
        (1 - alpha) * overlay[eye_mask == 1] + alpha * eye_color
    )
    return overlay


# ─── Core inference ───────────────────────────────────────────────────────────

@torch.no_grad()
def predict_image(models, x_tensor, device):
    """Run inference with one or more models (ensemble = avg softmax).

    Args:
        models:     list of loaded models
        x_tensor:   (1, 3, H, W) tensor on device
        device:     torch device

    Returns:
        eye_mask:   (H, W) 0/1 numpy array
        ring_mask:  (H, W) 0/1 numpy array
    """
    sum_eye = None
    sum_orb = None

    for model in models:
        logits_eye, logits_orb = model(x_tensor)

        # Handle deep_sup models (take main output only)
        if isinstance(logits_eye, tuple):
            logits_eye = logits_eye[0]
        if isinstance(logits_orb, tuple):
            logits_orb = logits_orb[0]

        softmax_eye = torch.softmax(logits_eye, dim=1)
        softmax_orb = torch.softmax(logits_orb, dim=1)

        # Initialize accumulator on first model
        if sum_eye is None:
            sum_eye = torch.zeros_like(softmax_eye)
            sum_orb = torch.zeros_like(softmax_orb)

        sum_eye += softmax_eye
        sum_orb += softmax_orb

    avg_eye = sum_eye / len(models)
    avg_orb = sum_orb / len(models)

    pred_eye  = torch.argmax(avg_eye, dim=1)[0].cpu().numpy()
    pred_orb  = torch.argmax(avg_orb, dim=1)[0].cpu().numpy()
    return pred_eye, pred_orb


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if not args.checkpoint:
        print("ERROR: at least one --checkpoint is required")
        sys.exit(1)

    # Resolve device
    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device
    device = torch.device(device_str)
    print(f"Device: {device}")

    # Load config
    cfg = None
    if args.config:
        cfg = load_config_from_yaml(args.config)
        # Normalize / resize config
        if "data" not in cfg:
            cfg["data"] = {}
        if "augmentation" not in cfg:
            cfg["augmentation"] = {}
        print(f"Loaded config from: {args.config}")

    # Load models
    models = []
    for cp_path in args.checkpoint:
        if not os.path.exists(cp_path):
            print(f"WARNING: checkpoint not found: {cp_path}")
            continue
        model = load_model_from_checkpoint(cp_path, cfg=cfg, device=device)
        models.append(model)
        print(f"Loaded: {cp_path}")

    if not models:
        print("ERROR: no valid checkpoints loaded")
        sys.exit(1)

    print(f"Ensemble: {len(models)} model(s)")

    # Build transform
    mean = [0.5, 0.5, 0.5]
    std  = [0.5, 0.5, 0.5]
    if cfg is not None:
        aug = cfg.get("augmentation", {})
        mean = aug.get("mean", mean)
        std  = aug.get("std", std)

    transform = build_inference_transform(
        image_size=args.image_size,
        mean=tuple(mean),
        std=tuple(std),
    )

    # Output dirs
    os.makedirs(args.output_dir, exist_ok=True)
    overlay_dir = os.path.join(args.output_dir, "overlays")
    masks_dir   = os.path.join(args.output_dir, "masks")
    if args.save_masks:
        os.makedirs(masks_dir, exist_ok=True)
        os.makedirs(overlay_dir, exist_ok=True)

    # Collect image files
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_files = []
    for f in os.listdir(args.input_dir):
        ext = os.path.splitext(f)[1].lower()
        if ext in supported_exts:
            image_files.append(f)
    image_files.sort()

    if not image_files:
        print(f"No images found in: {args.input_dir}")
        sys.exit(1)

    print(f"Found {len(image_files)} images. Processing...")

    results = []
    for fname in image_files:
        image_path = os.path.join(args.input_dir, fname)
        img_pil = Image.open(image_path).convert("RGB")

        W0, H0 = img_pil.size  # original resolution
        img_np_ori = np.array(img_pil, dtype=np.float32) / 255.0

        # Resize to inference size
        img_resized = img_pil.resize(
            (args.image_size, args.image_size), Image.Resampling.BILINEAR
        )
        img_np = np.array(img_resized, dtype=np.float32)

        # Transform
        aug = transform(image=img_np)
        x = aug["image"].unsqueeze(0).to(device)  # (1, 3, H, W)

        # Predict
        pred_eye, pred_orb = predict_image(models, x, device)

        # Resize masks back to original resolution
        eye_mask_ori = cv2.resize(
            pred_eye.astype(np.uint8),
            (W0, H0),
            interpolation=cv2.INTER_NEAREST,
        )
        orb_mask_ori = cv2.resize(
            pred_orb.astype(np.uint8),
            (W0, H0),
            interpolation=cv2.INTER_NEAREST,
        )

        # Pixel statistics
        eye_pixels = int(np.sum(eye_mask_ori == 1))
        orb_pixels = int(np.sum(orb_mask_ori == 1))
        total_seg  = eye_pixels + orb_pixels
        ratio = eye_pixels / total_seg if total_seg > 0 else 0.0

        results.append({
            "filename": fname,
            "eye_pixels": eye_pixels,
            "orb_pixels": orb_pixels,
            "total_pixels": total_seg,
            "ratio_eye_orb": round(ratio, 6),
        })

        # Save overlay
        overlay = overlay_two_masks(
            img_np_ori, eye_mask_ori, orb_mask_ori,
            alpha=args.overlay_alpha,
        )
        overlay_uint8 = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
        overlay_pil = Image.fromarray(overlay_uint8)

        name, _ = os.path.splitext(fname)
        overlay_name = f"{name}_overlay.png"
        overlay_pil.save(os.path.join(args.output_dir, overlay_name))

        if args.save_masks:
            eye_vis = (eye_mask_ori * 255).astype(np.uint8)
            orb_vis = (orb_mask_ori * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(masks_dir, f"{name}_eye.png"), eye_vis)
            cv2.imwrite(os.path.join(masks_dir, f"{name}_orb.png"), orb_vis)

        print(f"  {fname}  eye={eye_pixels:6d}  orb={orb_pixels:6d}  ratio={ratio:.4f}")

    # Save CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, args.csv_name)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved stats: {csv_path}")
    print(f"Saved {len(image_files)} overlay(s) to: {args.output_dir}/")

    # Summary
    if len(results) > 1:
        ratios = [r["ratio_eye_orb"] for r in results]
        print(f"\nSummary (n={len(results)}):")
        print(f"  eye_pixels:  mean={np.mean([r['eye_pixels'] for r in results]):.1f}  "
              f"std={np.std([r['eye_pixels'] for r in results]):.1f}")
        print(f"  orb_pixels:  mean={np.mean([r['orb_pixels'] for r in results]):.1f}  "
              f"std={np.std([r['orb_pixels'] for r in results]):.1f}")
        print(f"  ratio_eye:   mean={np.mean(ratios):.4f}  "
              f"std={np.std(ratios):.4f}  "
              f"min={np.min(ratios):.4f}  max={np.max(ratios):.4f}")


if __name__ == "__main__":
    main()