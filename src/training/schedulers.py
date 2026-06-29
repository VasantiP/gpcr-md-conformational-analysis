from __future__ import annotations

import math
import torch.optim as optim


def cosine_lr_with_warmup(
    optimizer: optim.Optimizer,
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr: float = 1e-6,
) -> None:
    """In-place cosine learning rate schedule with linear warmup.

    Call this once per optimizer step (not per epoch).

    Args:
        optimizer: The optimizer whose lr will be updated.
        step: Current global step count.
        total_steps: Total number of steps for the full run.
        peak_lr: Maximum learning rate reached after warmup.
        warmup_steps: Number of steps to linearly warm up to peak_lr.
        min_lr: Floor learning rate at end of cosine decay.
    """
    if step < warmup_steps:
        lr = peak_lr * step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))

    for pg in optimizer.param_groups:
        pg["lr"] = lr