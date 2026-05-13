"""
Metrics, visualization utilities, and helpers.
"""
import numpy as np
import torch


def dice_score_binary(pred, gt, eps=1e-6):
    """Dice coefficient for binary masks. Returns NaN if both are empty."""
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum()
    if union == 0:
        return np.nan
    return (2 * inter + eps) / (union + eps)


def iou_score_binary(pred, gt, eps=1e-6):
    """IoU (Jaccard) for binary masks. Returns NaN if both are empty."""
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    if union == 0:
        return np.nan
    return (inter + eps) / (union + eps)


def precision_recall_binary(pred, gt, eps=1e-6):
    """Precision and Recall for binary masks."""
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)
    tp = (pred * gt).sum()
    fp = (pred * (1 - gt)).sum()
    fn = ((1 - pred) * gt).sum()
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return precision, recall


def compute_dice_metrics(model, dataloader, device):
    """Compute per-class Dice scores on a dataloader.

    Returns:
        dict with keys: dice_eye, dice_orb, dice_avg, per_sample list
    """
    model.eval()
    dice_eye_vals = []
    dice_orb_vals = []

    with torch.no_grad():
        for imgs, mask_eye, mask_orb in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            logits_eye, logits_orb = model(imgs)

            # Handle deep supervision: use main output (index 0 of tuple)
            if isinstance(logits_eye, tuple):
                logits_eye = logits_eye[0]
            if isinstance(logits_orb, tuple):
                logits_orb = logits_orb[0]

            pred_eye = torch.argmax(logits_eye, dim=1).cpu().numpy()
            pred_orb = torch.argmax(logits_orb, dim=1).cpu().numpy()
            gt_eye = mask_eye.cpu().numpy()
            gt_orb = mask_orb.cpu().numpy()

            for i in range(pred_eye.shape[0]):
                dice_eye_vals.append(dice_score_binary(pred_eye[i], gt_eye[i]))
                dice_orb_vals.append(dice_score_binary(pred_orb[i], gt_orb[i]))

    dice_eye_mean = np.nanmean(dice_eye_vals)
    dice_orb_mean = np.nanmean(dice_orb_vals)
    dice_avg = (dice_eye_mean + dice_orb_mean) / 2.0

    return {
        "dice_eye": dice_eye_mean,
        "dice_orb": dice_orb_mean,
        "dice_avg": dice_avg,
        "dice_eye_per_sample": dice_eye_vals,
        "dice_orb_per_sample": dice_orb_vals,
    }


def compute_detailed_metrics(model, dataloader, device):
    """Compute comprehensive metrics: Dice, IoU, Precision, Recall per class.

    Returns dict with scalar means + per-sample arrays.
    """
    model.eval()
    results = {
        "dice_eye": [], "dice_orb": [],
        "iou_eye": [], "iou_orb": [],
        "prec_eye": [], "prec_orb": [],
        "rec_eye": [], "rec_orb": [],
    }

    with torch.no_grad():
        for imgs, mask_eye, mask_orb in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            logits_eye, logits_orb = model(imgs)

            if isinstance(logits_eye, tuple):
                logits_eye = logits_eye[0]
            if isinstance(logits_orb, tuple):
                logits_orb = logits_orb[0]

            pred_eye = torch.argmax(logits_eye, dim=1).cpu().numpy()
            pred_orb = torch.argmax(logits_orb, dim=1).cpu().numpy()
            gt_eye = mask_eye.cpu().numpy()
            gt_orb = mask_orb.cpu().numpy()

            for i in range(pred_eye.shape[0]):
                results["dice_eye"].append(dice_score_binary(pred_eye[i], gt_eye[i]))
                results["dice_orb"].append(dice_score_binary(pred_orb[i], gt_orb[i]))
                results["iou_eye"].append(iou_score_binary(pred_eye[i], gt_eye[i]))
                results["iou_orb"].append(iou_score_binary(pred_orb[i], gt_orb[i]))
                p_e, r_e = precision_recall_binary(pred_eye[i], gt_eye[i])
                p_o, r_o = precision_recall_binary(pred_orb[i], gt_orb[i])
                results["prec_eye"].append(p_e)
                results["prec_orb"].append(p_o)
                results["rec_eye"].append(r_e)
                results["rec_orb"].append(r_o)

    # Build summary dict with means + per-sample arrays
    summary = {}
    for k, v in results.items():
        arr = np.array(v)
        summary[k] = np.nanmean(arr)
        summary[f"{k}_per_sample"] = arr

    # Averages
    summary["dice_avg"] = (summary["dice_eye"] + summary["dice_orb"]) / 2.0
    summary["iou_avg"] = (summary["iou_eye"] + summary["iou_orb"]) / 2.0

    return summary


def vis_image(img):
    """Denormalize a torch tensor (C,H,W) to numpy (H,W,C) in [0,1]."""
    if torch.is_tensor(img):
        img = img.detach().cpu()
        img = img * 0.5 + 0.5
        img = img.clamp(0, 1)
        img = img.permute(1, 2, 0).numpy()
    else:
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        img = np.clip(img, 0, 1)
    return img


def overlay_binary(img, mask, color=(0, 1, 0), alpha=0.5):
    """Overlay a binary mask on an image."""
    overlay = img.copy()
    color = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    overlay[mask == 1] = (1 - alpha) * overlay[mask == 1] + alpha * color
    return overlay


def make_overlay(img, eye_mask, orb_mask, eye_color=(0, 0, 1), orb_color=(0, 1, 0), alpha=0.5):
    """Create overlay with both eye and orbit masks."""
    overlay = overlay_binary(img, orb_mask, color=orb_color, alpha=alpha)
    overlay = overlay_binary(overlay, eye_mask, color=eye_color, alpha=alpha)
    return overlay
