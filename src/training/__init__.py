"""src.training — Lightning module, losses, metrics, schedulers.

Public API:
    MDClassifierModule     LightningModule for trajectory classification
    compute_metrics        compute AUC/F1/recall from logits or probs
    get_loss_fn            return loss function for given output type
    cosine_lr_with_warmup  manual LR schedule
"""
from src.training.module import MDClassifierModule
from src.training.metrics import compute_metrics
from src.training.losses import get_loss_fn
from src.training.schedulers import cosine_lr_with_warmup

__all__ = [
    "MDClassifierModule",
    "compute_metrics",
    "get_loss_fn",
    "cosine_lr_with_warmup",
]