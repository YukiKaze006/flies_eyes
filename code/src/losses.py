"""
Loss functions for semantic segmentation.
Supports: CE, Dice, Focal, Tversky, Combined (CE+Dice).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for multi-class segmentation. Optimizes Dice coefficient."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Focal Loss: down-weights easy examples to focus on hard ones."""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class TverskyLoss(nn.Module):
    """Tversky loss: generalized Dice. alpha>beta penalizes FN more; beta>alpha penalizes FP more."""

    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
        tp = (probs * targets_one_hot).sum(dim=(2, 3))
        fp = (probs * (1 - targets_one_hot)).sum(dim=(2, 3))
        fn = ((1 - probs) * targets_one_hot).sum(dim=(2, 3))
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1 - tversky.mean()


class CombinedLoss(nn.Module):
    """CE + Dice combined loss, commonly used in modern segmentation."""

    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def build_criterion(cfg):
    """Build loss function from config.

    Config keys under training.loss:
        type: "ce" | "dice" | "focal" | "tversky" | "combined"
        class_weights: [w0, w1] (CE only)
        smooth: float (Dice/Tversky)
        alpha, gamma: float (Focal)
        alpha, beta: float (Tversky)
        ce_weight, dice_weight: float (Combined)
    """
    loss_cfg = cfg.get("training", {}).get("loss", {})
    loss_type = loss_cfg.get("type", "ce")

    if loss_type == "ce":
        class_weights = loss_cfg.get("class_weights")
        if class_weights is not None:
            return nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
        return nn.CrossEntropyLoss()

    elif loss_type == "dice":
        return DiceLoss(smooth=loss_cfg.get("smooth", 1.0))

    elif loss_type == "focal":
        return FocalLoss(
            alpha=loss_cfg.get("alpha", 0.25),
            gamma=loss_cfg.get("gamma", 2.0),
        )

    elif loss_type == "tversky":
        return TverskyLoss(
            alpha=loss_cfg.get("alpha", 0.5),
            beta=loss_cfg.get("beta", 0.5),
            smooth=loss_cfg.get("smooth", 1.0),
        )

    elif loss_type == "combined":
        return CombinedLoss(
            ce_weight=loss_cfg.get("ce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
        )

    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
