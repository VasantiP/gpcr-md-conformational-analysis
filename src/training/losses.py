"""Loss functions for multi-state trajectory classification.

Note on TCN vs Transformer/Mamba outputs:
    - Transformer and Mamba output raw logits → use binary_cross_entropy_with_logits
    - TCN outputs sigmoid probabilities → use binary_cross_entropy

The training module selects the correct loss via the `output_type` parameter
set in each model's config YAML.
"""

import torch
import torch.nn.functional as F


def label_smooth_bce_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    smooth: float = 0.1,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Label-smoothed BCE for models that output raw logits (Transformer, Mamba).

    Args:
        logits: Raw model output, shape (B,) or (B, 1).
        y: Binary targets, shape (B,).
        smooth: Label smoothing factor. 0.0 = no smoothing.
        pos_weight: Optional positive-class weight tensor for class imbalance.
    """
    y_smooth = y * (1 - smooth) + 0.5 * smooth
    return F.binary_cross_entropy_with_logits(
        logits.squeeze(-1), y_smooth, pos_weight=pos_weight
    )


def label_smooth_bce_probs(
    probs: torch.Tensor,
    y: torch.Tensor,
    smooth: float = 0.0,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Label-smoothed BCE for models that output probabilities (TCN).

    Args:
        probs: Sigmoid probabilities, shape (B,).
        y: Binary targets, shape (B,).
        smooth: Label smoothing factor.
        pos_weight: Scalar positive-class weight applied where y==1.
    """
    y_smooth = y * (1 - smooth) + 0.5 * smooth
    if pos_weight is not None:
        weight = torch.where(y == 1, pos_weight.expand_as(y), torch.ones_like(y))
    else:
        weight = None
    return F.binary_cross_entropy(probs.squeeze(-1), y_smooth, weight=weight)


def get_loss_fn(output_type: str):
    """Return the appropriate loss function for the model's output type.

    Args:
        output_type: "logits" (Transformer, Mamba) or "probs" (TCN).
    """
    if output_type == "logits":
        return label_smooth_bce_logits
    elif output_type == "probs":
        return label_smooth_bce_probs
    else:
        raise ValueError(
            f"Unknown output_type: {output_type!r}. Expected 'logits' or 'probs'."
        )