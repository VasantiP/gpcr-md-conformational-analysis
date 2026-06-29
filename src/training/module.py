"""LightningModule for multi-state GPCR trajectory classification.

This module owns:
    - The model (any nn.Module from the registry)
    - Loss computation
    - Optimizer and LR schedule
    - Metric logging (via W&B through Lightning's logger)

It does NOT own data loading — that lives in MDTrajectoryDataModule.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
from sklearn.metrics import classification_report, confusion_matrix

from src.training.losses import get_loss_fn
from src.training.metrics import compute_metrics
from src.training.schedulers import cosine_lr_with_warmup


class MDClassifierModule(pl.LightningModule):
    """Lightning wrapper around any trajectory classifier model.

    Args:
        model: An instantiated nn.Module. Use src.models.registry.get_model()
            to build from config.
        pos_weight: Ratio of negative to positive training samples, used to
            weight the positive class in the loss. Obtain from
            datamodule.pos_weight after setup().
        peak_lr: Maximum learning rate after warmup.
        weight_decay: AdamW weight decay.
        warmup_epochs: Number of epochs to linearly warm up to peak_lr.
        label_smooth: Label smoothing factor for BCE loss.
        accum_steps: Gradient accumulation steps (effective batch size
            = micro_batch_size * accum_steps).
        loader: Loader name, e.g. "esmif" or "scalar" — controls how batches are unpacked.
    """

    def __init__(
        self,
        model: nn.Module,
        pos_weight: float = 1.0,
        peak_lr: float = 3e-4,
        weight_decay: float = 1e-2,
        warmup_epochs: int = 8,
        label_smooth: float = 0.1,
        accum_steps: int = 1,
        loader: str = "esmif",
        output_type: str = "logits",
    ) -> None:
        super().__init__()
        self.model        = model
        self.peak_lr      = peak_lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.label_smooth = label_smooth
        self.accum_steps  = accum_steps
        self.loader       = loader
        self.output_type  = output_type
        self._loss_fn     = get_loss_fn(output_type)

        self.register_buffer(
            "pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32)
        )

        # Accumulated batch outputs — cleared each epoch
        self._train_logits: list[np.ndarray] = []
        self._train_y:      list[np.ndarray] = []
        self._val_logits:   list[np.ndarray] = []
        self._val_y:        list[np.ndarray] = []

        # Set by configure_optimizers — needed for manual LR schedule
        self._total_steps   = 0
        self._warmup_steps  = 0
        self._global_step_count = 0

        self.save_hyperparameters(ignore=["model"])

    # ------------------------------------------------------------------
    # Batch unpacking — one place to handle both dataset formats
    # ------------------------------------------------------------------

    def _unpack_batch(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract model inputs and labels from a batch.

        ESM-IF batch:  (esmif, res_mask, time_mask, frame_idxs, y)
        Scalar batch:  (X, y) where X is (B, F, T)
        """
        if self.loader == "esmif":
            esmif, res_mask, time_mask, frame_idxs, y = batch
            # Cast fp16 embeddings to fp32 for model compatibility
            inputs = (esmif.float(), res_mask, time_mask, frame_idxs)
        else:
            X, y = batch
            if X is None:   # all files missing in this batch
                return None, None
            inputs = (X,)
        return inputs, y

    def _forward(self, inputs) -> torch.Tensor:
        """Call model with the right argument signature."""
        return self.model(*inputs)
        
    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx: int) -> torch.Tensor | None:
        inputs, y = self._unpack_batch(batch)
        if inputs is None:
            return None

        y = y.to(self.device)
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            logits = self._forward(inputs)
            loss   = self._loss_fn(
                logits, y, self.label_smooth, self.pos_weight_tensor
            )

        self._train_logits.append(logits.detach().float().cpu().numpy().reshape(-1))
        self._train_y.append(y.cpu().numpy())

        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def on_train_epoch_end(self) -> None:
        if not self._train_logits:
            return
        m = compute_metrics(self._train_logits, self._train_y, self.output_type)
        self.log_dict({f"train/{k}": v for k, v in m.items()}, on_epoch=True)
        self._train_logits.clear()
        self._train_y.clear()

    # ------------------------------------------------------------------
    # Validation step
    # ------------------------------------------------------------------

    def validation_step(self, batch, batch_idx: int) -> None:
        inputs, y = self._unpack_batch(batch)
        if inputs is None:
            return

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            logits = self._forward(inputs)

        self._val_logits.append(logits.detach().float().cpu().numpy().reshape(-1))
        self._val_y.append(y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.array(y))

    def on_validation_epoch_end(self) -> None:
        if not self._val_logits:
            return
        m = compute_metrics(self._val_logits, self._val_y, self.output_type)
        self.log_dict({f"val/{k}": v for k, v in m.items()}, on_epoch=True, prog_bar=True)

        outputs = np.concatenate(self._val_logits)
        y       = np.concatenate(self._val_y)
        prob    = 1 / (1 + np.exp(-outputs)) if self.output_type == "logits" else outputs
        pred    = (prob >= 0.5).astype(int)
        print(f"\n  Val AUC: {m['auc']:.4f}  F1: {m['f1']:.4f}  "
              f"sR: {m['single_recall']:.3f}  mR: {m['multi_recall']:.3f}")

        self._val_logits.clear()
        self._val_y.clear()

    # ------------------------------------------------------------------
    # Test step — final evaluation on best checkpoint
    # ------------------------------------------------------------------

    def test_step(self, batch, batch_idx: int) -> None:
        self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self) -> None:
        if not self._val_logits:
            return
        m = compute_metrics(self._val_logits, self._val_y, self.output_type)
        self.log_dict({f"test/{k}": v for k, v in m.items()})

        outputs = np.concatenate(self._val_logits)
        y       = np.concatenate(self._val_y)
        prob    = 1 / (1 + np.exp(-outputs)) if self.output_type == "logits" else outputs
        pred    = (prob >= 0.5).astype(int)

        print("\n" + "=" * 60)
        print("FINAL TEST RESULTS")
        print("=" * 60)
        print(classification_report(y, pred, target_names=["single", "multi"]))
        print("Confusion matrix:")
        print(confusion_matrix(y, pred))
        print(f"Test AUC: {m['auc']:.4f}")

        self._val_logits.clear()
        self._val_y.clear()

    # ------------------------------------------------------------------
    # Optimizer and LR schedule
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.peak_lr,
            weight_decay=self.weight_decay,
        )

        # We manage LR manually via cosine_lr_with_warmup called in
        # on_before_optimizer_step, so we return no scheduler here.
        # Total steps are set by the trainer in on_train_start.
        return optimizer

    def on_train_start(self) -> None:
        """Compute total and warmup steps once trainer is fully set up."""
        steps_per_epoch = math.ceil(
            self.trainer.estimated_stepping_batches / self.trainer.max_epochs
        )
        self._total_steps  = self.trainer.estimated_stepping_batches
        self._warmup_steps = self.warmup_epochs * steps_per_epoch
        self._global_step_count = 0

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """Apply LR schedule before each optimizer step."""
        cosine_lr_with_warmup(
            optimizer,
            step=self._global_step_count,
            total_steps=self._total_steps,
            peak_lr=self.peak_lr,
            warmup_steps=self._warmup_steps,
        )
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self._global_step_count += 1
        self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True)