"""
Training and evaluation loops.
Supports configurable loss, LR schedulers, deep supervision, gradient clipping.
"""
import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

import copy

from .utils import compute_dice_metrics, compute_detailed_metrics
from .losses import build_criterion


def _compute_loss(criterion, logits, targets):
    """Compute loss for one head. Handles deep supervision (logits is tuple)."""
    if isinstance(logits, tuple):
        # Deep supervision: weighted sum of losses at each depth
        # Weights: main=1.0, ds1=0.5, ds2=0.25 (deeper = more weight)
        weights = [1.0, 0.5, 0.25]
        loss = 0.0
        for i, (lgt, w) in enumerate(zip(logits, weights)):
            loss = loss + w * criterion(lgt, targets)
        return loss
    else:
        return criterion(logits, targets)


def train_one_epoch(model, dataloader, criterion, optimizer, device, grad_clip=0.0):
    """Run one training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X = batch_X.to(device, non_blocking=True)
        batch_eye = batch_eye.to(device, non_blocking=True)
        batch_orb = batch_orb.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits_eye, logits_orb = model(batch_X)
        loss_eye = _compute_loss(criterion, logits_eye, batch_eye)
        loss_orb = _compute_loss(criterion, logits_orb, batch_orb)
        loss = loss_eye + loss_orb
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Run validation: loss + Dice scores.
    For deep-sup models, only the main output is used for Dice computation.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X = batch_X.to(device, non_blocking=True)
        batch_eye = batch_eye.to(device, non_blocking=True)
        batch_orb = batch_orb.to(device, non_blocking=True)

        logits_eye, logits_orb = model(batch_X)
        loss_eye = _compute_loss(criterion, logits_eye, batch_eye)
        loss_orb = _compute_loss(criterion, logits_orb, batch_orb)
        total_loss += (loss_eye + loss_orb).item()
        n_batches += 1

    val_loss = total_loss / n_batches
    metrics = compute_detailed_metrics(model, dataloader, device)
    return {"val_loss": val_loss, **metrics}


def _build_scheduler(optimizer, cfg):
    """Build LR scheduler from config.

    Config keys under training.scheduler:
        type: "cosine" | "plateau" | "onecycle" | null (none)
        T_max: int (cosine, default = num_epochs)
        eta_min: float (cosine, default 1e-7)
        factor: float (plateau, default 0.5)
        patience: int (plateau, default 10)
        pct_start: float (onecycle, default 0.3)
        max_lr: float (onecycle, default = base_lr * 10)
    """
    train_cfg = cfg.get("training", {})
    sched_cfg = train_cfg.get("scheduler", {})
    sched_type = sched_cfg.get("type")
    num_epochs = train_cfg.get("num_epochs", 300)
    steps_per_epoch = sched_cfg.get("steps_per_epoch")  # optionally set by caller

    if sched_type is None or sched_type == "none":
        return None

    if sched_type == "cosine":
        T_max = sched_cfg.get("T_max", num_epochs)
        eta_min = sched_cfg.get("eta_min", 1e-7)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min,
        )

    elif sched_type == "plateau":
        factor = sched_cfg.get("factor", 0.5)
        patience = sched_cfg.get("patience", 10)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=factor, patience=patience,
        )

    elif sched_type == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("OneCycleLR requires steps_per_epoch to be set")
        max_lr = sched_cfg.get("max_lr", train_cfg["lr"] * 10)
        pct_start = sched_cfg.get("pct_start", 0.3)
        total_steps = num_epochs * steps_per_epoch
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start,
        )

    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")


def train_one_fold(cfg, model, train_loader, val_loader, logger):
    """Train one fold. Returns (best_dice_avg, stopped_early, best_epoch)."""
    train_cfg = cfg["training"]
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)

    criterion = build_criterion(cfg)
    deep_sup = getattr(model, 'deep_sup', False)

    lr = train_cfg.get("lr", 1e-4)
    weight_decay = train_cfg.get("weight_decay", 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = _build_scheduler(optimizer, cfg)
    if scheduler is not None:
        print(f"  Scheduler: {type(scheduler).__name__}")

    num_epochs = train_cfg.get("num_epochs", 300)
    val_every = train_cfg.get("val_every", 5)
    grad_clip = train_cfg.get("grad_clip", 0.0)
    save_every = train_cfg.get("save_every", 0)

    es_cfg = train_cfg.get("early_stopping", {})
    es_patience = es_cfg.get("patience", 0)
    es_min_delta = es_cfg.get("min_delta", 1e-4)

    best_dice_avg = -1.0
    epochs_no_improve = 0
    best_weights = None
    best_epoch = 0
    stopped_early = False

    sched_type = train_cfg.get("scheduler", {}).get("type")
    step_per_batch = (sched_type == "onecycle")

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=grad_clip,
        )
        logger.log_metrics({"train_loss": train_loss}, epoch)

        if scheduler is not None and not step_per_batch:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                pass
            else:
                scheduler.step()

        if epoch % val_every == 0 or epoch == num_epochs:
            val_results = validate(model, val_loader, criterion, device)
            logger.log_metrics(val_results, epoch)

            if scheduler is not None and isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_results["dice_avg"])

            cur_dice = val_results["dice_avg"]
            if cur_dice - best_dice_avg > es_min_delta:
                best_dice_avg = cur_dice
                epochs_no_improve = 0
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                logger.save_checkpoint(model, optimizer, epoch, name="best")
            else:
                epochs_no_improve += 1

            if es_patience > 0 and epochs_no_improve >= es_patience:
                stopped_early = True
                break

        if save_every > 0 and epoch % save_every == 0:
            logger.save_checkpoint(model, optimizer, epoch, name=f"epoch_{epoch}")

    if best_weights is not None:
        model.load_state_dict(best_weights)
    logger.save_checkpoint(model, optimizer, num_epochs, name="final")

    return best_dice_avg, stopped_early, best_epoch


def train(cfg, model, train_loader, val_loader, logger):
    """Full training loop with early stopping. Legacy single-fold entry point."""
    best_dice, stopped, _ = train_one_fold(cfg, model, train_loader, val_loader, logger)
    return model, best_dice, stopped


@torch.no_grad()
def test_model(model, dataloader, criterion, device):
    """Final evaluation on held-out test set. Returns detailed metrics dict."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X = batch_X.to(device, non_blocking=True)
        batch_eye = batch_eye.to(device, non_blocking=True)
        batch_orb = batch_orb.to(device, non_blocking=True)

        logits_eye, logits_orb = model(batch_X)
        loss_eye = _compute_loss(criterion, logits_eye, batch_eye)
        loss_orb = _compute_loss(criterion, logits_orb, batch_orb)
        total_loss += (loss_eye + loss_orb).item()
        n_batches += 1

    test_loss = total_loss / n_batches
    metrics = compute_detailed_metrics(model, dataloader, device)
    metrics["test_loss"] = test_loss

    return metrics


@torch.no_grad()
def ensemble_inference(models, dataloader, device):
    """Ensemble inference: average softmax probabilities from multiple models.

    Args:
        models: list of trained models (in eval mode)
        dataloader: test data loader
        device: torch device

    Returns:
        dict of ensemble metrics (Dice, IoU, Precision, Recall)
    """
    for model in models:
        model.eval()

    # Count total samples (iterate dataloader once)
    n_samples = sum(len(batch[0]) for batch in dataloader)
    B0 = next(iter(dataloader))[1].shape[1:]  # mask shape (H, W)

    softmax_eye_all = torch.zeros(n_samples, 2)
    softmax_orb_all = torch.zeros(n_samples, 2)
    gt_eye_all  = np.zeros((n_samples, *B0), dtype=np.uint8)
    gt_orb_all  = np.zeros((n_samples, *B0), dtype=np.uint8)

    idx = 0
    for batch_X, batch_eye, batch_orb in dataloader:
        batch_X = batch_X.to(device, non_blocking=True)
        B = batch_X.size(0)

        gt_eye_all[idx:idx+B] = batch_eye.numpy()
        gt_orb_all[idx:idx+B] = batch_orb.numpy()

        sum_eye = torch.zeros(B, 2).to(device)
        sum_orb = torch.zeros(B, 2).to(device)

        for model in models:
            logits_eye, logits_orb = model(batch_X)
            if isinstance(logits_eye, tuple):
                logits_eye = logits_eye[0]
            if isinstance(logits_orb, tuple):
                logits_orb = logits_orb[0]
            sum_eye += torch.softmax(logits_eye, dim=1)
            sum_orb += torch.softmax(logits_orb, dim=1)

        softmax_eye_all[idx:idx+B] = sum_eye.cpu() / len(models)
        softmax_orb_all[idx:idx+B] = sum_orb.cpu() / len(models)
        idx += B

    pred_eye = torch.argmax(softmax_eye_all, dim=1).numpy()
    pred_orb = torch.argmax(softmax_orb_all, dim=1).numpy()

    from .utils import dice_score_binary, iou_score_binary, precision_recall_binary

    results = {
        "dice_eye": [], "dice_orb": [],
        "iou_eye": [], "iou_orb": [],
        "prec_eye": [], "prec_orb": [],
        "rec_eye": [], "rec_orb": [],
    }
    for i in range(n_samples):
        results["dice_eye"].append(dice_score_binary(pred_eye[i], gt_eye_all[i]))
        results["dice_orb"].append(dice_score_binary(pred_orb[i], gt_orb_all[i]))
        results["iou_eye"].append(iou_score_binary(pred_eye[i], gt_eye_all[i]))
        results["iou_orb"].append(iou_score_binary(pred_orb[i], gt_orb_all[i]))
        p_e, r_e = precision_recall_binary(pred_eye[i], gt_eye_all[i])
        p_o, r_o = precision_recall_binary(pred_orb[i], gt_orb_all[i])
        results["prec_eye"].append(p_e)
        results["prec_orb"].append(p_o)
        results["rec_eye"].append(r_e)
        results["rec_orb"].append(r_o)

    summary = {}
    for k, v in results.items():
        arr = np.array(v)
        summary[k] = float(np.nanmean(arr))
    summary["dice_avg"] = (summary["dice_eye"] + summary["dice_orb"]) / 2.0
    summary["iou_avg"]  = (summary["iou_eye"]  + summary["iou_orb"])  / 2.0
    return summary
