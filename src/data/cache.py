"""Local SSD caching for training data on slow filesystems.

Copies only the chunk files referenced in the training CSV to local SSD
before training starts. Supports three source types:
    - GCS URI:      gs://bucket-name/path/to/chunks
    - GCS mount:    /home/jupyter/gcs_mount/path/to/chunks  (gcsfuse)
    - Local disk:   /path/to/chunks  (no-op, already fast)

This is the standard pattern for both:
    - Vertex AI Workbench: GCS mount or gs:// URI → local NVMe
    - Vertex AI Custom Jobs: gs:// URI → local SSD at job startup

Why this matters:
    GCS reads have ~5-20ms latency per file. With multiple DataLoader
    workers each loading a new chunk every batch, this adds up to minutes
    of I/O wait per epoch. Local NVMe reads are ~0.1ms — 50-200x faster.

Usage in train.py:
    from src.data.cache import maybe_cache_chunks
    data_cfg["root_dir"] = maybe_cache_chunks(data_cfg, local_cache_dir)
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from tqdm import tqdm


# Default local cache location — fast NVMe on both Workbench and Custom Jobs
DEFAULT_LOCAL_CACHE = "/tmp/chunk_cache"


# ---------------------------------------------------------------------------
# Filesystem detection
# ---------------------------------------------------------------------------

def is_slow_filesystem(path: str | Path) -> bool:
    """Return True if path is on a slow filesystem that benefits from caching."""
    path_str = str(path)
    slow_indicators = [
        "gs://",        # GCS URI — direct bucket access
        "gcs_mount",    # gcsfuse mount (common Workbench convention)
        "gcs/",         # alternative gcsfuse mount path
        "/fuse/",       # generic FUSE mount
    ]
    return any(ind in path_str for ind in slow_indicators)


def is_gcs_uri(path: str | Path) -> bool:
    """Return True if path is a GCS URI (gs://bucket/prefix)."""
    return str(path).startswith("gs://")


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Parse gs://bucket-name/prefix into (bucket_name, prefix).

    Examples:
        gs://my-bucket/data/chunks  ->  ("my-bucket", "data/chunks")
        gs://my-bucket              ->  ("my-bucket", "")
    """
    without_scheme = uri[5:]  # strip "gs://"
    parts          = without_scheme.split("/", 1)
    bucket_name    = parts[0]
    prefix         = parts[1] if len(parts) > 1 else ""
    return bucket_name, prefix


# ---------------------------------------------------------------------------
# GCS URI download
# ---------------------------------------------------------------------------

def _download_from_gcs(
    bucket_name: str,
    prefix: str,
    filenames: list[str],
    local_dir: Path,
) -> list[str]:
    """Download specific files from a GCS bucket to local_dir.

    Lists all blobs under prefix recursively (one API call) to build
    a filename -> blob map, then downloads only the files we need.
    This mirrors the rglob approach used for filesystem sources and
    handles any subdirectory structure without hardcoding path patterns.

    Args:
        bucket_name: GCS bucket name (without gs://).
        prefix: Path prefix within the bucket.
        filenames: List of bare filenames to download (no directory).
        local_dir: Local destination directory.

    Returns:
        List of filenames that could not be found in the bucket.
    """
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    # List all .npy blobs under prefix in one API call — mirrors rglob
    print(f"  Listing blobs under gs://{bucket_name}/{prefix} ...")
    available = {
        Path(blob.name).name: blob
        for blob in bucket.list_blobs(prefix=prefix)
        if blob.name.endswith(".npy")
    }
    print(f"  Found {len(available)} .npy files in bucket")

    not_found   = [n for n in filenames if n not in available]
    to_download = [
        (available[n], local_dir / n)
        for n in filenames
        if n in available and not (local_dir / n).exists()
    ]

    if not_found:
        print(f"  Warning: {len(not_found)} files not found in bucket "
              f"(first 3: {not_found[:3]})")

    for blob, dst in tqdm(to_download, desc="Downloading from GCS", unit="file"):
        blob.download_to_filename(str(dst))

    return not_found


# ---------------------------------------------------------------------------
# Filesystem copy
# ---------------------------------------------------------------------------

def _copy_from_filesystem(
    source_dir: Path,
    filenames: list[str],
    local_dir: Path,
) -> list[str]:
    """Copy specific files from a local or gcsfuse-mounted directory.

    Searches recursively under source_dir and copies flat into local_dir.

    Args:
        source_dir: Source directory (local or gcsfuse mount).
        filenames: List of bare filenames to copy.
        local_dir: Local destination directory.

    Returns:
        List of filenames not found under source_dir.
    """
    print(f"  Scanning {source_dir} for {len(filenames)} files...")
    available = {f.name: f for f in source_dir.rglob("*.npy")}

    not_found = [n for n in filenames if n not in available]
    to_copy   = [(available[n], local_dir / n)
                 for n in filenames if n in available]

    for src, dst in tqdm(to_copy, desc="Copying chunks", unit="file"):
        shutil.copy2(src, dst)

    return not_found


# ---------------------------------------------------------------------------
# Main cache function
# ---------------------------------------------------------------------------

def cache_csv_chunks(
    source_dir: str | Path,
    filepaths: list[str],
    local_dir: str | Path = DEFAULT_LOCAL_CACHE,
    force: bool = False,
) -> Path:
    """Copy only the chunk files listed in filepaths to local_dir.

    Supports both GCS URIs (gs://bucket/prefix) and filesystem paths
    (local disk or gcsfuse mount). Flattens subdirectory structure —
    all files are cached flat in local_dir using filename only.

    Args:
        source_dir: Source — either gs://bucket/prefix or a filesystem path.
        filepaths: List of filepath values from the CSV (filenames or
            relative paths; only the filename portion is used).
        local_dir: Destination on local SSD.
        force: Re-copy even if files already exist locally.

    Returns:
        Path to the local cache directory.
    """
    source_str = str(source_dir)
    local_dir  = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    # Strip any directory prefix — use filename only for flat local cache
    filenames = [Path(fp).name for fp in filepaths]

    # Check which are already cached
    if not force:
        missing = [n for n in filenames if not (local_dir / n).exists()]
    else:
        missing = list(filenames)

    if not missing:
        print(f"  Local cache already complete: {len(filenames)} files in {local_dir}")
        return local_dir

    # Check disk space for filesystem sources (can't stat GCS cheaply)
    if not is_gcs_uri(source_str):
        source_path = Path(source_str)
        sample      = list(source_path.rglob("*.npy"))[:10]
        if sample:
            avg_bytes = sum(f.stat().st_size for f in sample) / len(sample)
            est_bytes = avg_bytes * len(missing)
            free      = shutil.disk_usage(local_dir).free
            if est_bytes > free * 0.9:
                raise RuntimeError(
                    f"Insufficient disk space to cache data.\n"
                    f"  Need ~{est_bytes / 1e9:.1f} GB, "
                    f"available: {free / 1e9:.1f} GB\n"
                    f"  Use --local-cache-dir to point at a larger disk, "
                    f"or --no-cache to read directly from source."
                )

    print(
        f"\nCaching {len(missing)} chunk files "
        f"({len(filenames) - len(missing)} already cached)\n"
        f"  From: {source_str}\n"
        f"  To:   {local_dir}"
    )

    t0 = time.time()

    if is_gcs_uri(source_str):
        bucket_name, prefix = parse_gcs_uri(source_str)
        not_found = _download_from_gcs(bucket_name, prefix, missing, local_dir)
    else:
        not_found = _copy_from_filesystem(Path(source_str), missing, local_dir)

    elapsed  = time.time() - t0
    n_copied = len(missing) - len(not_found)

    if not_found:
        print(f"  Warning: {len(not_found)} files not found in source "
              f"(first 3: {not_found[:3]})")

    if n_copied > 0:
        total_gb = sum(
            (local_dir / n).stat().st_size
            for n in missing if (local_dir / n).exists()
        ) / 1e9
        speed = total_gb / elapsed * 1e3 if elapsed > 0 else 0
        print(
            f"  Cache complete: {n_copied} files copied, "
            f"{total_gb:.2f} GB in {elapsed:.0f}s "
            f"({speed:.1f} MB/s)"
        )

    return local_dir


# ---------------------------------------------------------------------------
# Entry point called from train.py
# ---------------------------------------------------------------------------

def maybe_cache_chunks(
    data_cfg: dict,
    local_cache_dir: str = DEFAULT_LOCAL_CACHE,
    force: bool = False,
) -> str:
    """Cache chunk files to local SSD if root_dir is on a slow filesystem.

    Reads the list of required files from the CSV rather than copying
    the entire source directory — only files used in training are cached.

    Supports both gs:// URIs (for Vertex AI Custom Jobs) and gcsfuse
    mount paths (for Vertex AI Workbench).

    Call this before datamodule.setup(). Returns the root_dir to use.

    Args:
        data_cfg: The data section of the training config.
            Must have 'root_dir' and 'csv' keys.
        local_cache_dir: Where to store the local cache.
        force: Re-copy even if files exist locally.

    Returns:
        root_dir string to use for training (local cache or original).
    """
    import pandas as pd

    root_dir = data_cfg.get("root_dir", "")
    if not root_dir:
        return root_dir

    if not is_slow_filesystem(root_dir):
        print(f"  root_dir is local — skipping cache: {root_dir}")
        return root_dir

    csv_path = data_cfg.get("csv", "")
    if not csv_path:
        print("  Warning: no CSV configured — skipping cache")
        return root_dir

    # Handle GCS URIs — Path.exists() doesn't work for gs:// paths
    if is_gcs_uri(csv_path):
        from google.cloud import storage as gcs_storage
        parts = csv_path[5:].split("/", 1)
        bucket_name, blob_path = parts[0], parts[1]
        local_csv = f"/tmp/{Path(blob_path).name}"
        if not Path(local_csv).exists():
            print(f"  Downloading CSV from {csv_path}")
            gcs_storage.Client().bucket(bucket_name).blob(blob_path) \
                .download_to_filename(local_csv)
        csv_path = local_csv
    elif not Path(csv_path).exists():
        print(f"  Warning: CSV not found at {csv_path!r} — skipping cache")
        return root_dir

    df        = pd.read_csv(csv_path)
    filepaths = df["filepath"].unique().tolist()

    source_type = "GCS URI" if is_gcs_uri(root_dir) else "GCS mount"
    print(f"  root_dir is on a slow filesystem ({source_type}): {root_dir}")

    local_dir = cache_csv_chunks(
        source_dir = root_dir,
        filepaths  = filepaths,
        local_dir  = local_cache_dir,
        force      = force,
    )
    return str(local_dir)