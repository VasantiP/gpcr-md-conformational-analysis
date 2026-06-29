"""MDChunkDataset — loads individual MD trajectory chunks.

filepath    relative path to .npy file under root_dir
y           binary label (0 = single-state, 1 = multi-state)

For GCS root_dirs (gs://...) a filename index is built once at init time
so chunk paths can be resolved without per-item metadata calls.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd


class MDChunkDataset:
    """Unified chunk dataset driven by a filepath column in the metadata CSV.

    Args:
        meta_df:  DataFrame with at least columns [filepath, y].
        root_dir: Root directory that filepath values are relative to.
                  Supports local paths and gs:// URIs.
        loader_fn: Callable with signature
            loader_fn(fpath: str | Path, row: pd.Series, **loader_kwargs) -> dict
        **loader_kwargs: Forwarded to loader_fn on every call.
    """

    def __init__(
        self,
        meta_df: pd.DataFrame,
        root_dir: str | Path,
        loader_fn: Callable,
        **loader_kwargs,
    ) -> None:
        self.meta          = meta_df.reset_index(drop=True)
        self.root_dir      = str(root_dir)  # keep as str — Path() collapses gs:// to gs:/
        self.loader_fn     = loader_fn
        self.loader_kwargs = loader_kwargs

        self._validate()

        # For GCS root dirs, build a filename→full URI lookup once at init
        # to avoid per-item existence checks.
        self._gcs_index: dict[str, str] | None = None
        if self.root_dir.startswith("gs://"):
            self._gcs_index = self._build_gcs_index(self.root_dir)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        missing_cols = {"filepath", "y"} - set(self.meta.columns)
        if missing_cols:
            raise ValueError(
                f"CSV is missing required columns: {missing_cols}. "
                f"Found: {list(self.meta.columns)}"
            )
        if not self.root_dir.startswith("gs://"):
            n_missing = sum(
                not Path(self.root_dir, row["filepath"]).exists()
                for _, row in self.meta.iterrows()
            )
            if n_missing:
                print(f"  Warning: {n_missing}/{len(self.meta)} files not found "
                      f"under {self.root_dir}")

    def _build_gcs_index(self, root_dir: str) -> dict[str, str]:
        """List all .npy files under root_dir recursively → fname: full_uri."""
        from google.cloud import storage as _gcs
        client      = _gcs.Client()
        bucket_name = root_dir[5:].split("/")[0]
        prefix      = "/".join(root_dir[5:].split("/")[1:]).strip("/") + "/"
        index: dict[str, str] = {}
        print(f"  Indexing GCS chunks under gs://{bucket_name}/{prefix} ...")
        for blob in client.bucket(bucket_name).list_blobs(prefix=prefix):
            fname = blob.name.rsplit("/", 1)[-1]
            if fname.endswith(".npy"):
                index[fname] = f"gs://{bucket_name}/{blob.name}"
        print(f"  Indexed {len(index)} chunk files.")
        return index

    def _resolve_path(self, filepath: str) -> str | Path:
        """Resolve a filepath entry to a full path or GCS URI."""
        fname = Path(filepath).name
        if self._gcs_index is not None:
            if fname not in self._gcs_index:
                raise FileNotFoundError(
                    f"{fname} not found in GCS index for {self.root_dir}"
                )
            return self._gcs_index[fname]
        return Path(self.root_dir) / filepath

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        row   = self.meta.iloc[idx]
        fpath = self._resolve_path(row["filepath"])
        return self.loader_fn(fpath, row, **self.loader_kwargs)