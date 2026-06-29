"""diagnose_embedding_variance.py

Measures whether ESM-IF embeddings vary meaningfully across frames within a
trajectory chunk, or whether they essentially collapse to a single representation
regardless of conformational state.

Three quantities are computed for each embedding dimension, then summarised:

  within_var   Mean variance of frame embeddings within a chunk, averaged
               across chunks. High = embeddings change across frames.

  between_traj_var  Variance of chunk mean-embeddings across chunks of the
                    same protein. High = different trajectory windows look
                    different even for the same protein.

  between_prot_var  Variance of protein mean-embeddings across proteins.
                    This is the "family identity" signal.

Key ratio:
  within_var / between_prot_var
    << 1  -> embeddings mostly encode protein identity; frames look the same
    ~0.1+ -> meaningful conformational signal frame-to-frame

Usage (Vertex AI via submit_jobs.py --experiment diagnose):
    The job passes --csv and --root-dir as gs:// URIs.

Usage (local):
    python diagnose_embedding_variance.py \\
        --csv gs://cs229-central/data/metadata/gpcrmd_v2.csv \\
        --root-dir gs://cs229-central/data/raw_esmif_chunks \\
        --n-chunks 200 \\
        --output gs://cs229-central/diagnostics/embedding_variance.json
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# GCS helpers (copied from probe_esmif.py for self-containedness)
# ---------------------------------------------------------------------------

def _gcs_client():
    from google.cloud import storage as gcs
    return gcs.Client()


def _download_csv_if_gcs(path: str) -> str:
    if not path.startswith("gs://"):
        return path
    parts = path[5:].split("/", 1)
    local = f"/tmp/{parts[1].replace('/', '_')}"
    if not os.path.exists(local):
        print(f"  Downloading CSV from {path}")
        _gcs_client().bucket(parts[0]).blob(parts[1]).download_to_filename(local)
    return local


def _load_npy_gcs(gcs_uri: str) -> np.ndarray:
    """Load a .npy file from a gs:// URI into memory."""
    parts = gcs_uri[5:].split("/", 1)
    blob = _gcs_client().bucket(parts[0]).blob(parts[1])
    data = blob.download_as_bytes()
    return np.load(io.BytesIO(data))      # (T, R, 512)


def _resolve_chunk_uri(root_dir: str, filepath: str) -> str:
    """Build full GCS URI for a chunk file."""
    fname = Path(filepath).name
    # Try train/ then test/ subdir — same logic as probe_esmif.py
    for subdir in ("train", "test", ""):
        candidate = (
            f"{root_dir.rstrip('/')}/{subdir}/{fname}"
            if subdir else
            f"{root_dir.rstrip('/')}/{fname}"
        )
        return candidate   # we'll let the actual download fail if wrong
    return f"{root_dir.rstrip('/')}/{fname}"


# ---------------------------------------------------------------------------
# Core diagnostic
# ---------------------------------------------------------------------------

def compute_variance_stats(
    df: pd.DataFrame,
    root_dir: str,
    n_chunks: int,
    seed: int = 42,
) -> dict:
    """
    Sample n_chunks from the CSV, load each chunk, and compute:
      - within-chunk frame variance (mean over chunks)
      - between-chunk variance for same protein
      - between-protein variance

    Returns a dict of summary statistics.
    """
    rng = np.random.default_rng(seed)

    # Sample chunks — stratified by protein to ensure multiple chunks per protein
    proteins = df["traj_id"].unique()
    rng.shuffle(proteins)

    sampled_rows = []
    for prot in proteins:
        prot_rows = df[df["traj_id"] == prot]
        n = min(3, len(prot_rows))   # up to 3 chunks per protein
        sampled_rows.append(prot_rows.sample(n=n, random_state=int(seed)))
        if sum(len(r) for r in sampled_rows) >= n_chunks:
            break

    sample_df = pd.concat(sampled_rows).head(n_chunks).reset_index(drop=True)
    print(f"  Sampled {len(sample_df)} chunks from {sample_df['traj_id'].nunique()} proteins")

    # Per-chunk statistics
    chunk_means   = []   # (n_chunks, 512) — mean embedding per chunk
    chunk_stds    = []   # (n_chunks, 512) — std across frames per chunk
    chunk_labels  = []   # protein id per chunk

    failed = 0
    for i, row in sample_df.iterrows():
        uri = _resolve_chunk_uri(root_dir, row["filepath"])
        try:
            arr = _load_npy_gcs(uri)          # (T, R, 512)
            # Mean-pool residues -> (T, 512)
            frame_means = arr.mean(axis=1)
            chunk_means.append(frame_means.mean(axis=0))   # (512,)
            chunk_stds.append(frame_means.std(axis=0))     # (512,) — within-chunk
            chunk_labels.append(row["traj_id"])
            if (i + 1) % 20 == 0:
                print(f"  Loaded {i+1}/{len(sample_df)} chunks...")
        except Exception as e:
            print(f"  Warning: failed to load {uri}: {e}")
            failed += 1

    chunk_means  = np.array(chunk_means)   # (N, 512)
    chunk_stds   = np.array(chunk_stds)    # (N, 512)
    chunk_labels = np.array(chunk_labels)

    print(f"  Loaded {len(chunk_means)} chunks ({failed} failed)")

    # 1. Within-chunk frame variance (averaged across chunks and dimensions)
    within_var_per_dim = chunk_stds.mean(axis=0) ** 2   # (512,) — mean variance per dim
    within_var_mean    = float(within_var_per_dim.mean())
    within_std_mean    = float(chunk_stds.mean())        # mean std across frames

    # 2. Between-chunk variance for the same protein
    between_traj_vars = []
    for prot in np.unique(chunk_labels):
        mask = chunk_labels == prot
        if mask.sum() < 2:
            continue
        prot_chunk_means = chunk_means[mask]             # (k, 512)
        between_traj_vars.append(prot_chunk_means.var(axis=0))
    between_traj_var_mean = float(np.mean(between_traj_vars)) if between_traj_vars else float("nan")

    # 3. Between-protein variance
    protein_means = []
    for prot in np.unique(chunk_labels):
        mask = chunk_labels == prot
        protein_means.append(chunk_means[mask].mean(axis=0))
    protein_means = np.array(protein_means)              # (P, 512)
    between_prot_var_mean = float(protein_means.var(axis=0).mean())

    # Key ratio
    ratio = within_var_mean / between_prot_var_mean if between_prot_var_mean > 0 else float("nan")

    results = {
        "n_chunks":                  len(chunk_means),
        "n_proteins":                int(np.unique(chunk_labels).shape[0]),
        "within_chunk_var_mean":     within_var_mean,
        "within_chunk_std_mean":     within_std_mean,
        "between_traj_var_mean":     between_traj_var_mean,
        "between_prot_var_mean":     between_prot_var_mean,
        "within_over_between_prot":  ratio,
        "interpretation": (
            "Embeddings mostly encode protein identity; "
            "little frame-to-frame conformational signal."
            if ratio < 0.05 else
            "Moderate frame-to-frame variation — "
            "some conformational signal present."
            if ratio < 0.20 else
            "Strong frame-to-frame variation — "
            "ESM-IF embeddings meaningfully encode conformational state."
        ),
    }

    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(results: dict, output: str) -> None:
    text = json.dumps(results, indent=2)
    print("\n=== EMBEDDING VARIANCE DIAGNOSTIC ===")
    print(text)

    if output.startswith("gs://"):
        from google.cloud import storage as gcs
        parts = output[5:].split("/", 1)
        gcs.Client().bucket(parts[0]).blob(parts[1]).upload_from_string(
            text, content_type="application/json"
        )
        print(f"\nResults saved to {output}")
    else:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text)
        print(f"\nResults saved to {output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",      required=True,
                   help="Master CSV path (local or gs://)")
    p.add_argument("--root-dir", required=True,
                   help="Chunk root directory (local or gs://)")
    p.add_argument("--split",    default="protein_holdout",
                   help="Which split to sample from (default: protein_holdout)")
    p.add_argument("--n-chunks", type=int, default=200,
                   help="Number of chunks to sample (default: 200)")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--output",   default="gs://cs229-central/diagnostics/embedding_variance.json",
                   help="Where to save results (local path or gs://)")
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    t0 = time.time()

    print(f"CSV:       {args.csv}")
    print(f"Root dir:  {args.root_dir}")
    print(f"Split:     {args.split}")
    print(f"N chunks:  {args.n_chunks}")

    # Load CSV
    local_csv = _download_csv_if_gcs(args.csv)
    df = pd.read_csv(local_csv)

    # Filter to requested split (train rows only — same as probe)
    split_col = "split" if "split" in df.columns else None
    if split_col:
        train_label = f"{args.split}_train"
        df = df[df[split_col] == train_label].reset_index(drop=True)
        print(f"  Using {len(df)} train rows (split={train_label})")
    else:
        print("  No split column found — using all rows")

    results = compute_variance_stats(
        df       = df,
        root_dir = args.root_dir,
        n_chunks = args.n_chunks,
        seed     = args.seed,
    )
    results["elapsed_s"] = round(time.time() - t0, 1)

    save_results(results, args.output)


if __name__ == "__main__":
    main(parse_args())