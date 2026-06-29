"""train.py — single entry point for all model training.

Usage:
    python train.py --config configs/transformer.yaml
    python train.py --config configs/mamba.yaml
    python train.py --config configs/transformer.yaml --split family_holdout
    python train.py --config configs/transformer.yaml \\
        --train-csv /path/to/train.csv --test-csv /path/to/test.csv

Override any config key from the command line:
    python train.py --config configs/transformer.yaml --epochs 40 --peak-lr 1e-4

W&B logging is enabled automatically if wandb is installed.
Set WANDB_MODE=disabled to turn it off.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)

# Optional W&B logger — gracefully disabled if wandb not installed
try:
    from pytorch_lightning.loggers import WandbLogger
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

from src.data.datamodule import MDTrajectoryDataModule
from src.data.cache import maybe_cache_chunks
from src.models.registry import get_model
from src.training.module import MDClassifierModule


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply CLI overrides on top of YAML config values."""
    overrides = {
        "split":      args.split,
        "train_csv":  args.train_csv,
        "test_csv":   args.test_csv,
        "csv":        args.csv,
        "root_dir":   args.root_dir,
        "epochs":     args.epochs,
        "peak_lr":    args.peak_lr,
        "batch_size": args.batch_size,
        "run_name":   args.run_name,
        "seed":       args.seed,
    }
    for key, val in overrides.items():
        if val is not None:
            # Route to the right sub-dict
            if key in ("split", "train_csv", "test_csv", "csv", "root_dir", "batch_size"):
                cfg["data"][key] = val
            elif key in ("epochs", "peak_lr", "seed"):
                cfg["training"][key] = val
            elif key == "run_name":
                cfg.setdefault("wandb", {})["name"] = val
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    cfg  = load_config(args.config)
    cfg  = apply_overrides(cfg, args)
    seed = cfg.get("training", {}).get("seed", 42)
    pl.seed_everything(seed, workers=True)

    model_cfg    = cfg["model"]
    data_cfg     = cfg["data"]
    train_cfg    = cfg["training"]
    wandb_cfg    = cfg.get("wandb", {})

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    # Cache chunks to local SSD if root_dir is on a slow filesystem (GCS mount).
    # This is a no-op if root_dir is already on local disk.
    if not args.no_cache:
        data_cfg["root_dir"] = maybe_cache_chunks(
            data_cfg,
            local_cache_dir = args.local_cache_dir,
            force           = args.force_cache,
        )
    else:
        print(f"  Caching disabled — reading directly from {data_cfg.get('root_dir')}")

    # Extract known datamodule args; remaining keys become loader_kwargs
    _known = {"split", "loader", "csv", "root_dir",
              "batch_size", "num_workers", "test_split_name",
              "dataset", "fp16"}  # dataset and fp16 are config-only; not passed to datamodule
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

    # ------------------------------------------------------------------
    # Model — build from registry using config kwargs
    # ------------------------------------------------------------------
    model_name  = model_cfg.pop("name")
    output_type = model_cfg.pop("output_type", "logits")  # extract before passing to model
    model_kwargs = {k: v for k, v in model_cfg.items() if v is not None}

    # TCN: infer num_inputs from first training sample if not in config
    if model_name == "tcn" and "num_inputs" not in model_kwargs:
        import numpy as _np
        sample_row  = datamodule.train_meta.iloc[0]
        sample_path = datamodule._train_ds.npy_dir / sample_row["chunk_file"]
        n_features  = _np.load(sample_path).shape[1]
        model_kwargs["num_inputs"] = n_features
        print(f"  TCN num_inputs auto-detected: {n_features}")

    model    = get_model(model_name, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {model_name}  output_type={output_type}  ({n_params:,} parameters)")

    # ------------------------------------------------------------------
    # Lightning module
    # ------------------------------------------------------------------
    module = MDClassifierModule(
        model         = model,
        pos_weight    = train_cfg.get("pos_weight") or datamodule.pos_weight,
        peak_lr       = train_cfg.get("peak_lr", 3e-4),
        weight_decay  = train_cfg.get("weight_decay", 1e-2),
        warmup_epochs = train_cfg.get("warmup_epochs", 8),
        label_smooth  = train_cfg.get("label_smooth", 0.1),
        accum_steps   = train_cfg.get("accum_steps", 1),
        loader        = data_cfg.get("loader", "esmif"),
        output_type   = output_type,
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    # Use --output-dir if explicitly passed; fall back to AIP_MODEL_DIR (Vertex AI managed).
    # We prefer --output-dir so checkpoints go to a known GCS path in our bucket.
    # NOTE: do NOT use pathlib.Path for GCS URIs — it collapses gs:// to gs:/
    import os as _os
    _base = args.output_dir or _os.environ.get("AIP_MODEL_DIR") or "/tmp/runs"
    _run_name = wandb_cfg.get("name") or model_name
    if str(_base).startswith("gs://"):
        output_dir = f"{_base.rstrip('/')}/{_run_name}"
    else:
        output_dir = Path(_base) / _run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dir = str(output_dir)

    callbacks = [
        ModelCheckpoint(
            dirpath   = output_dir,
            filename  = "best-{epoch:02d}-{val/auc:.4f}",
            monitor   = "val/auc",
            mode      = "max",
            save_last = True,
        ),
        EarlyStopping(
            monitor  = "val/auc",
            patience = train_cfg.get("patience", 20),
            mode     = "max",
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # ------------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------------
    logger = None
    if _WANDB_AVAILABLE and not args.no_wandb:
        logger = WandbLogger(
            project = wandb_cfg.get("project", "gpcr-multistate"),
            name    = wandb_cfg.get("name"),
            tags    = wandb_cfg.get("tags", []),
            config  = cfg,
        )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = pl.Trainer(
        max_epochs          = train_cfg.get("epochs", 80),
        accelerator         = "gpu" if torch.cuda.is_available() else "cpu",
        devices             = 1,
        precision           = "16-mixed" if torch.cuda.is_available() else 32,
        accumulate_grad_batches = train_cfg.get("accum_steps", 1),
        gradient_clip_val   = 1.0,
        callbacks           = callbacks,
        logger              = logger,
        log_every_n_steps   = 10,
        deterministic       = False,
        fast_dev_run        = args.fast_dev_run,  # runs 1 batch train+val then exits
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    # Resume from checkpoint if specified — handle both local and GCS paths
    ckpt_path = None
    if args.resume:
        if str(args.resume).startswith("gs://") or Path(args.resume).exists():
            ckpt_path = args.resume
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)

    # ------------------------------------------------------------------
    # Final evaluation on best checkpoint
    # ------------------------------------------------------------------
    print("\nRunning final evaluation on best checkpoint...")
    trainer.test(module, datamodule=datamodule, ckpt_path="best")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train GPCR multi-state classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config",      required=True,  help="Path to YAML config file")
    p.add_argument("--output-dir",  default="/tmp/runs", help="Root directory for run outputs")
    p.add_argument("--resume",      default=None,   help="Path to checkpoint to resume from")
    p.add_argument("--fast-dev-run", action="store_true",
                   help="Run 1 train+val batch then exit — smoke test only, no checkpoint saved")
    p.add_argument("--no-wandb",    action="store_true", help="Disable W&B logging")
    p.add_argument("--csv",         default=None, help="Path to master CSV (overrides config; supports gs:// URIs)")
    p.add_argument("--root-dir",    default=None, help="Root directory for chunk files (overrides config; supports gs:// URIs)")
    p.add_argument("--run-name",    default=None,   help="W&B run name (overrides config)")
    p.add_argument("--seed",        type=int, default=None, help="Random seed (overrides config)")
    p.add_argument("--local-cache-dir", default="/tmp/chunk_cache",
                   help="Local SSD path for caching GCS chunks (default: /tmp/chunk_cache)")
    p.add_argument("--force-cache",     action="store_true",
                   help="Re-copy chunks even if local cache already exists")
    p.add_argument("--no-cache",        action="store_true",
                   help="Skip local caching — read directly from root_dir")

    # Data overrides
    p.add_argument("--split",       default=None,   help="Split preset name (overrides config)")
    p.add_argument("--train-csv",   default=None,   help="Train CSV path (overrides split preset)")
    p.add_argument("--test-csv",    default=None,   help="Test CSV path (overrides split preset)")
    p.add_argument("--batch-size",  type=int, default=None, help="Batch size (overrides config)")

    # Training overrides
    p.add_argument("--epochs",      type=int,   default=None, help="Max epochs (overrides config)")
    p.add_argument("--peak-lr",     type=float, default=None, help="Peak LR (overrides config)")

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())