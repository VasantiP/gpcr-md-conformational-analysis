"""LightningDataModule for multi-state GPCR trajectory classification.

Design principles:
    - One master CSV per dataset, with a `split` column for train/test assignment
    - DATASETS registry maps dataset names to (csv_path, root_dir)
    - LOADER_REGISTRY (in loaders.py) maps loader names to loading logic
    - Switching dataset or split is a one-line config change
    - No filename construction logic — filepath column drives everything

Config YAML example:
    data:
      dataset: gpcrmd_v1         # key in DATASETS registry
      split: protein_holdout     # value of the split column to use for train
      loader: esmif              # key in LOADER_REGISTRY
      batch_size: 16
      num_workers: 4
      # loader-specific kwargs:
      max_frames: 64
      max_res: 300
      fp16: true
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from src.data.dataset import MDChunkDataset
from src.data.loaders import get_loader
from src.data.cache import maybe_cache_chunks

# ---------------------------------------------------------------------------
# Split name conventions
# The split column in the CSV can contain any values — these are just
# the conventions used by the generate_split_files.py scripts.
# ---------------------------------------------------------------------------
#
# protein_holdout:  train = "protein_holdout_train"
#                   test  = "protein_holdout_test"
#   Proteins split at protein level; same family can appear in both.
#
# family_holdout:   train = "family_holdout_train"
#                   test  = "family_holdout_test"
#   Entire GPCR families held out from training entirely.
#
# The datamodule derives train/test split values as:
#   "{split}_train" and "{split}_test"
# Override with test_split_name if your CSV uses different conventions.


class MDTrajectoryDataModule(pl.LightningDataModule):
    """DataModule for MD trajectory multi-state classification.

    Args:
        csv: Path to the master CSV file (local path or gs:// URI).
            Must have columns: filepath, y, split.
        root_dir: Root directory for chunk .npy files (local or gs:// URI).
        split: Split strategy name. Train rows have split=="{split}_train",
            test rows have split=="{split}_test" in the master CSV.
        loader: Name of a loader in LOADER_REGISTRY (e.g. "esmif", "scalar").
        batch_size: Batch size for train and test loaders.
        num_workers: DataLoader worker processes.
        test_split_name: Override the test split label if your CSV uses
            a non-standard convention (default: "{split}_test").
        **loader_kwargs: Passed directly to the loader_fn.
            ESM-IF: max_frames, max_res, fp16
            Scalar: feature_cols, frac
    """

    def __init__(
        self,
        csv: str,
        root_dir: str,
        split: str = "protein_holdout",
        loader: str = "esmif",
        batch_size: int = 16,
        num_workers: int = 4,
        test_split_name: str | None = None,
        local_cache_dir: str = "/tmp/chunk_cache",
        use_cache: bool = True,
        force_cache: bool = False,
        **loader_kwargs,
    ) -> None:
        super().__init__()

        # Store paths as-is — do NOT wrap in Path() since GCS URIs
        # (gs://bucket/...) are collapsed to gs:/bucket/... by pathlib.
        if not csv:
            raise ValueError("csv path is required")
        if not root_dir:
            raise ValueError("root_dir is required")

        self.csv_path  = csv
        self.root_dir  = root_dir
        self.split           = split
        self.loader_name     = loader
        self.batch_size      = batch_size
        self.num_workers     = num_workers
        self.train_split_val = f"{split}_train"
        self.test_split_val  = test_split_name or f"{split}_test"
        self.local_cache_dir = local_cache_dir
        self.use_cache       = use_cache
        self.force_cache     = force_cache
        self.loader_kwargs   = loader_kwargs

        self.train_meta: pd.DataFrame | None = None
        self.test_meta:  pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Convenience properties used by the LightningModule
    # ------------------------------------------------------------------

    @property
    def pos_weight(self) -> float:
        """Ratio of negative to positive samples in the training set."""
        if self.train_meta is None:
            raise RuntimeError("Call setup() before accessing pos_weight.")
        n_pos = int(self.train_meta["y"].sum())
        n_neg = len(self.train_meta) - n_pos
        return n_neg / max(n_pos, 1)

    @property
    def n_train(self) -> int:
        return len(self.train_meta) if self.train_meta is not None else 0

    @property
    def n_test(self) -> int:
        return len(self.test_meta) if self.test_meta is not None else 0

    # ------------------------------------------------------------------
    # cache_chunks
    #
    # Cache chunks to local SSD if root_dir is on a slow filesystem (GCS mount).
    # ------------------------------------------------------------------
    def cache_chunks(self) -> None:
        """Copy chunks from a gs:// root_dir to local SSD, and repoint
        self.root_dir at the local copy.  No-op if caching is disabled or
        root_dir is already local.  
        IMPORTANT: Call this function before setup()."""
        if not self.use_cache:
            print(f"  Caching disabled — reading directly from {self.root_dir}")
            return
        self.root_dir = maybe_cache_chunks(
            {"root_dir": self.root_dir, "csv": self.csv_path},
            local_cache_dir = self.local_cache_dir,
            force           = self.force_cache,
        )

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        # Load master CSV and filter by split column.
        # The split values (e.g. 'aminergic_protein_holdout_train') may live in
        # a dedicated split column other than 'split' — detect this automatically.
        df = pd.read_csv(self.csv_path)

        # Find which column contains the requested split values.
        # Try the canonical 'split' column first, then any other column.
        split_col = None
        for col in df.columns:
            vals = df[col].dropna().unique()
            if self.train_split_val in vals:
                split_col = col
                break

        if split_col is None:
            raise ValueError(
                f"No rows with split={self.train_split_val!r} in {self.csv_path}. "
                f"Available split values across all columns: "
                f"{sorted(set(v for col in df.columns for v in df[col].dropna().unique() if isinstance(v, str) and 'split' in v.lower() or 'holdout' in v.lower()))}"
            )

        self.train_meta = df[df[split_col] == self.train_split_val].reset_index(drop=True)
        self.test_meta  = df[df[split_col] == self.test_split_val].reset_index(drop=True)

        if len(self.train_meta) == 0:
            raise ValueError(
                f"No rows with split={self.train_split_val!r} in column {split_col!r} "
                f"of {self.csv_path}."
            )
        if len(self.test_meta) == 0:
            raise ValueError(
                f"No rows with split={self.test_split_val!r} in column {split_col!r} "
                f"of {self.csv_path}."
            )

        # Resolve loader — merge registry defaults with config overrides
        loader_cfg    = get_loader(self.loader_name)
        loader_fn     = loader_cfg["loader_fn"]
        self._collate = loader_cfg["collate_fn"]
        kwargs        = {**loader_cfg["defaults"], **self.loader_kwargs}

        self._train_ds = MDChunkDataset(self.train_meta, self.root_dir, loader_fn, **kwargs)
        self._test_ds  = MDChunkDataset(self.test_meta,  self.root_dir, loader_fn, **kwargs)

        n_pos = int(self.train_meta["y"].sum())
        n_neg = len(self.train_meta) - n_pos
        print(
            f"\nDataModule ready"
            f"\n  csv:      {self.csv_path}"
            f"\n  split:    {self.split}"
            f"  (train={self.train_split_val}, test={self.test_split_val})"
            f"\n  loader:   {self.loader_name}"
            f"\n  train:    {len(self.train_meta)} chunks"
            f"  ({n_neg} neg / {n_pos} pos  pos_weight={self.pos_weight:.2f})"
            f"\n  test:     {len(self.test_meta)} chunks"
        )

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        return self.val_dataloader()