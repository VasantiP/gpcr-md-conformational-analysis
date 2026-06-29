from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, recall_score


def compute_metrics(
    outputs_list: list[np.ndarray],
    y_list: list[np.ndarray],
    output_type: str = "logits",
) -> dict[str, float]:
    """Compute classification metrics from lists of batch outputs and labels.

    Args:
        outputs_list: List of numpy arrays of model outputs (one per batch).
            Either raw logits (Transformer, Mamba) or probabilities (TCN).
        y_list: List of numpy arrays of binary labels (one per batch).
        output_type: "logits" or "probs" — controls sigmoid conversion.

    Returns:
        Dict with keys: auc, f1, single_recall, multi_recall, accuracy.
    """
    outputs = np.concatenate(outputs_list)
    y       = np.concatenate(y_list)

    prob = 1 / (1 + np.exp(-outputs)) if output_type == "logits" else outputs
    pred = (prob >= 0.5).astype(int)

    auc = roc_auc_score(y, prob) if len(np.unique(y)) > 1 else float("nan")
    f1  = f1_score(y, pred, average="macro", zero_division=0)
    sR  = recall_score(y, pred, pos_label=0, zero_division=0)  # single-state recall
    mR  = recall_score(y, pred, pos_label=1, zero_division=0)  # multi-state recall
    acc = float((pred == y.astype(int)).mean())

    return {"auc": auc, "f1": f1, "single_recall": sR, "multi_recall": mR, "accuracy": acc}