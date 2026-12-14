# Extracted computational definitions for the final manuscript.
from __future__ import annotations

def _torch():
    try:
        import torch
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError('PyTorch is required for loss calculation') from exc
    return (torch, F)

def multiclass_dice_loss(logits, target, ignore_index: int=255, epsilon: float=1e-06):
    torch, F = _torch()
    num_classes = logits.shape[1]
    valid = target != ignore_index
    safe_target = target.clone()
    safe_target[~valid] = 0
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_float = valid.unsqueeze(1).float()
    probabilities = F.softmax(logits, dim=1) * valid_float
    one_hot = one_hot * valid_float
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    present = one_hot.sum(dim=(0, 2, 3)) > 0
    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)
    if present.any():
        return 1.0 - dice[present].mean()
    return logits.sum() * 0.0
