"""evaluate.py — evaluate a saved checkpoint on any dataset split.

Loads a trained model from a checkpoint and runs evaluation on the
specified dataset and split. Useful for:
    - Evaluating a protein_holdout model on the family_holdout test set
    - Running a checkpoint on newly downloaded GPCRmd v2 data
    - Cross-dataset evaluation

Usage:
    # Evaluate best checkpoint on its original test split
    python evaluate.py \\
        --checkpoint /tmp/runs/transformer/best-epoch=42-val/auc=0.8123.ckpt \\
        --config     configs/transformer.yaml

    # Evaluate on a different split (e.g. family holdout)
    python evaluate.py \\
        --checkpoint /tmp/runs/transformer/best.ckpt \\
        --config     configs/transformer.yaml \\
        --split      family_holdout

    # Evaluate on a completely different dataset
    python evaluate.py \\
        --checkpoint /tmp/runs/transformer/best.ckpt \\
        --config     configs/transformer.yaml \\
        --dataset    gpcrmd_v2 \\
        --split      protein_holdout

    # Save per-sample predictions to CSV
    python evaluate.py \\
        --checkpoint /tmp/runs/transformer/best.ckpt \\
        --config     configs/transformer.yaml \\
        --save-preds results/predictions.csv
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix

from src.data import MDTrajectoryDataModule
from src.models import get_model
from src.training import MDClassifierModule, compute_metrics


# ---------------------------------------------------------------------------
# Config loading (shared with train.py)
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    module: MDClassifierModule,
    datamodule: MDTrajectoryDataModule,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run evaluation on the test split.

    Returns:
        metrics:  dict of AUC, F1, recall values
        all_prob: predicted probabilities, shape (N,)
        all_y:    true labels, shape (N,)
    """
    module.eval()
    module.to(device)

    loader      = datamodule.test_dataloader()
    all_outputs = []
    all_y       = []

    with torch.no_grad():
        for batch in loader:
            inputs, y = module._unpack_batch(batch)
            if inputs is None:
                continue

            inputs = tuple(
                t.to(device) if isinstance(t, torch.Tensor) else t
                for t in inputs
            )

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = module._forward(inputs)

            all_outputs.append(out.float().cpu().numpy().reshape(-1))
            all_y.append(y.numpy() if isinstance(y, torch.Tensor) else np.array(y))

    outputs = np.concatenate(all_outputs)
    y       = np.concatenate(all_y)
    metrics = compute_metrics([outputs], [y], module.output_type)

    if module.output_type == "logits":
        prob = 1 / (1 + np.exp(-outputs))
    else:
        prob = outputs

    return metrics, prob, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Git hash:   {_git_hash()}")

    # Load config
    cfg          = load_config(args.config)
    model_cfg    = cfg["model"]
    data_cfg     = cfg["data"]
    train_cfg    = cfg["training"]

    # Apply CLI overrides
    if args.csv:
        data_cfg["csv"] = args.csv
    if args.root_dir:
        data_cfg["root_dir"] = args.root_dir
    if args.split:
        data_cfg["split"] = args.split

    # Build datamodule
    _known = {"split", "loader", "csv", "root_dir",
              "batch_size", "num_workers", "test_split_name",
              "dataset", "fp16"}
    loader_kwargs = {k: v for k, v in data_cfg.items()
                     if k not in _known and v is not None}

    datamodule = MDTrajectoryDataModule(
        csv             = data_cfg["csv"],
        root_dir        = data_cfg["root_dir"],
        split           = data_cfg.get("split", "protein_holdout"),
        loader          = data_cfg.get("loader", "esmif"),
        batch_size      = data_cfg.get("batch_size", 16),
        num_workers     = data_cfg.get("num_workers", 4),
        test_split_name = data_cfg.get("test_split_name"),
        **loader_kwargs,
    )
    datamodule.setup()

    # Build model and load checkpoint
    model_name  = model_cfg.pop("name")
    output_type = model_cfg.pop("output_type", "logits")
    model_kwargs = {k: v for k, v in model_cfg.items() if v is not None}
    model = get_model(model_name, **model_kwargs)

    module = MDClassifierModule.load_from_checkpoint(
        args.checkpoint,
        model       = model,
        output_type = output_type,
        map_location = device,
    )

    print(
        f"\nEvaluating on: csv={datamodule.csv_path}  "
        f"split={datamodule.split}  "
        f"({datamodule.n_test} test chunks)"
    )

    # Run evaluation
    metrics, prob, y = evaluate(module, datamodule, device)
    pred = (prob >= 0.5).astype(int)

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  AUC:           {metrics['auc']:.4f}")
    print(f"  F1 (macro):    {metrics['f1']:.4f}")
    print(f"  Single recall: {metrics['single_recall']:.4f}")
    print(f"  Multi recall:  {metrics['multi_recall']:.4f}")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print()
    print(classification_report(y, pred, target_names=["single", "multi"]))
    print("Confusion matrix:")
    cm = confusion_matrix(y, pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

    # Optionally save per-sample predictions
    if args.save_preds:
        pred_df = datamodule.test_meta.copy()
        pred_df["prob"]    = prob
        pred_df["pred"]    = pred
        pred_df["correct"] = (pred == y.astype(int)).astype(int)

        save_str = str(args.save_preds)
        if save_str.startswith("gs://"):
            from google.cloud import storage as _gcs
            parts = save_str[5:].split("/", 1)
            _gcs.Client().bucket(parts[0]).blob(parts[1]).upload_from_string(
                pred_df.to_csv(index=False).encode(), content_type="text/csv"
            )
        else:
            save_path = Path(save_str)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(save_path, index=False)
        print(f"\nPer-sample predictions saved to {save_str}")

    # Optionally save metrics JSON
    if args.save_metrics:
        import json
        result = {
            "checkpoint":  args.checkpoint,
            "config":      args.config,
            "csv":         str(datamodule.csv_path),
            "split":       datamodule.split,
            "n_test":      datamodule.n_test,
            "git_hash":    _git_hash(),
            **metrics,
        }
        result_json = json.dumps(result, indent=2)
        save_str = str(args.save_metrics)
        if save_str.startswith("gs://"):
            from google.cloud import storage as _gcs
            parts = save_str[5:].split("/", 1)
            _gcs.Client().bucket(parts[0]).blob(parts[1]).upload_from_string(
                result_json, content_type="application/json"
            )
        else:
            save_path = Path(save_str)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(result_json)
        print(f"Metrics saved to {save_str}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a saved checkpoint on any dataset split",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint",   required=True,
                   help="Path to .ckpt file")
    p.add_argument("--config",       required=True,
                   help="Config YAML used to train the model")
    p.add_argument("--csv",          default=None,
                   help="Override CSV path (supports gs:// URIs)")
    p.add_argument("--root-dir",     default=None,
                   help="Override root dir for chunks (supports gs:// URIs)")
    p.add_argument("--split",        default=None,
                   help="Override split strategy (default: from config)")
    p.add_argument("--save-preds",   default=None,
                   help="Save per-sample predictions to this CSV path")
    p.add_argument("--save-metrics", default=None,
                   help="Save summary metrics to this JSON path")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())