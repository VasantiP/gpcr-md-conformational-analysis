"""Loader functions for MD trajectory chunk files.

Each loader_fn has the signature:
    loader_fn(fpath: Path, row: pd.Series, **kwargs) -> dict | tuple

The returned value is passed directly to the collate_fn, so the loader
and collate_fn are always paired. See LOADER_REGISTRY below.

Adding a new embedding type (e.g. SaProt, ESM-3):
    1. Write a load_<name> function here
    2. Write a collate_<name> function here
    3. Add both to LOADER_REGISTRY under a new key
    4. Set loader: <name> in your config YAML
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# ESM-IF loader
# Per-frame per-residue embeddings, shape (T, R, 512)
# Used by: Transformer, Mamba
# ---------------------------------------------------------------------------

def load_esmif(
    fpath: Path,
    row: pd.Series,
    max_frames: int | None = None,
    max_res: int | None = None,
    fp16: bool = True,
    shuffle_frames: str = "none",   # "none" | "frames_only" | "frames_and_idx"
) -> dict:
    """Load one ESM-IF chunk file.

    Args:
        shuffle_frames:
            "none"           — original temporal order (default)
            "frames_only"    — frames permuted, frame_idxs kept sequential.
                               Breaks temporal content while preserving ALiBi distances.
            "frames_and_idx" — frames AND their positional indices both permuted.
                               Destroys both content and positional signal.

    Returns a dict with keys: esmif, res_mask, frame_idxs, y.
    """
    if str(fpath).startswith("gs://"):
        import io
        from google.cloud import storage as _gcs
        parts = str(fpath)[5:].split("/", 1)
        data  = _gcs.Client().bucket(parts[0]).blob(parts[1]).download_as_bytes()
        arr   = np.load(io.BytesIO(data), mmap_mode=None)[:]
    else:
        arr = np.load(fpath, mmap_mode="r")[:]             # (T, R, 512)

    if max_frames and arr.shape[0] > max_frames:
        sel = np.sort(np.random.choice(arr.shape[0], max_frames, replace=False))
        arr = arr[sel]

    if max_res and arr.shape[1] > max_res:
        arr = arr[:, :max_res]

    T = arr.shape[0]
    frame_idxs = np.arange(T, dtype=np.int64)

    if shuffle_frames != "none":
        perm = np.random.permutation(T)
        arr = arr[perm]                           # shuffle frame content
        if shuffle_frames == "frames_and_idx":
            frame_idxs = frame_idxs[perm]        # also shuffle positional indices

    mask  = np.isfinite(arr.astype(np.float32).sum(-1))  # (T, R)
    dtype = np.float16 if fp16 else np.float32
    arr   = arr.astype(dtype)
    arr   = np.where(mask[..., None], arr, dtype(0.0))

    return {
        "esmif":      torch.from_numpy(arr),
        "res_mask":   torch.from_numpy(mask),
        "frame_idxs": torch.from_numpy(frame_idxs),
        "y":          float(row["y"]),
    }


def collate_esmif(batch: list[dict]) -> tuple[torch.Tensor, ...]:
    """Pad a batch of ESM-IF dicts to (B, T_max, R_max, D).

    Returns: esmif, res_mask, time_mask, frame_idxs, y
    """
    T_max = max(b["esmif"].shape[0] for b in batch)
    R_max = max(b["esmif"].shape[1] for b in batch)
    B     = len(batch)
    D     = batch[0]["esmif"].shape[2]
    dtype = batch[0]["esmif"].dtype

    esmif      = torch.zeros(B, T_max, R_max, D, dtype=dtype)
    res_mask   = torch.zeros(B, T_max, R_max, dtype=torch.bool)
    time_mask  = torch.ones(B, T_max, dtype=torch.bool)   # True = padding
    frame_idxs = torch.zeros(B, T_max, dtype=torch.long)
    y          = torch.zeros(B)

    for i, b in enumerate(batch):
        T, R = b["esmif"].shape[:2]
        esmif[i, :T, :R]    = b["esmif"]
        res_mask[i, :T, :R] = b["res_mask"]
        time_mask[i, :T]    = False
        frame_idxs[i, :T]   = b["frame_idxs"]
        y[i]                = b["y"]

    return esmif, res_mask, time_mask, frame_idxs, y


# ---------------------------------------------------------------------------
# Scalar loader
# Handcrafted features, shape (T, F) — RMSD, Rg, TM3-TM6, TICA, etc.
# Used by: TCN
# ---------------------------------------------------------------------------

def load_scalar(
    fpath: Path,
    row: pd.Series,
    feature_cols: list[int] | None = None,
    frac: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load one scalar feature chunk file.

    Returns (features, label) where features is (F, T) for Conv1d,
    or None if the file is missing.
    """
    if not fpath.is_file():
        return None

    data  = np.load(fpath)                                 # (T, F)
    n_use = max(1, int(len(data) * frac))
    data  = data[:n_use]

    if feature_cols is not None:
        data = data[:, list(feature_cols)]

    data = np.nan_to_num(data, nan=0.0).astype(np.float32)
    return torch.from_numpy(data.T), torch.tensor(float(row["y"]))  # (F, T), scalar


def collate_scalar(
    batch: list[tuple | None],
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """Pad variable-length scalar chunks, skipping missing files.

    Returns: X (B, F, T_max), y (B,) — or (None, None) if all missing.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None

    features, labels = zip(*batch)
    T_max      = max(f.shape[1] for f in features)
    n_features = features[0].shape[0]
    B          = len(features)

    X = torch.zeros(B, n_features, T_max)
    y = torch.stack(labels)

    for i, f in enumerate(features):
        T = f.shape[1]
        X[i, :, :T] = f
        if T < T_max:
            X[i, :, T:] = f[:, -1:].expand(-1, T_max - T)

    return X, y


# ---------------------------------------------------------------------------
# Registry — maps loader name to (loader_fn, collate_fn, default_kwargs)
# ---------------------------------------------------------------------------

LOADER_REGISTRY: dict[str, dict] = {
    "esmif": {
        "loader_fn":   load_esmif,
        "collate_fn":  collate_esmif,
        "defaults": {
            "max_frames": 64,
            "max_res":    300,
            "fp16":       True,
        },
    },
    "scalar": {
        "loader_fn":   load_scalar,
        "collate_fn":  collate_scalar,
        "defaults": {
            "feature_cols": None,
            "frac":         1.0,
        },
    },
    # To add SaProt embeddings:
    # "saprot": {
    #     "loader_fn":  load_saprot,
    #     "collate_fn": collate_saprot,
    #     "defaults":   {"max_frames": 64, "fp16": True},
    # },
}


def get_loader(name: str) -> dict:
    """Return loader config dict for the given loader name."""
    if name not in LOADER_REGISTRY:
        raise KeyError(
            f"Unknown loader {name!r}. Available: {sorted(LOADER_REGISTRY.keys())}"
        )
    return LOADER_REGISTRY[name]