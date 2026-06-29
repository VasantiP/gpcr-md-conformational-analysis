"""probe_esmif.py — Linear probe on mean-pooled ESM-IF embeddings.

Tests whether a logistic regression on static ESM-IF features (no temporal
processing) can match the transformer's AUROC. If it can, the transformer
is not meaningfully using trajectory dynamics.

Usage (local / Workbench, GCS-mounted):
    python probe_esmif.py \\
        --csv data/metadata/gpcrmd_v2.csv \\
        --root-dir /home/jupyter/gcs_mount/data/raw_esmif_chunks \\
        --split protein_holdout family_holdout

Usage (Vertex AI Custom Job via submit_jobs.py):
    python jobs/submit_jobs.py --experiment probe

    The job passes --root-dir as a gs:// URI; chunks are streamed
    directly from GCS via google-cloud-storage without a local cache.

Pooling strategies compared
───────────────────────────
mean_TR   Mean over frames & residues -> 512-dim
          Closest to "what a single crystal structure knows".
          If this matches the transformer, dynamics add nothing.

first_T   First frame only, mean residues -> 512-dim
          Pure static: equivalent to a single MD snapshot at t=0.

last_T    Last frame only, mean residues -> 512-dim
          End-state of the trajectory.

std_T     Std of per-frame residue means -> 512-dim
          Captures motion magnitude. If std_T > mean_TR, the degree
          of movement is more predictive than protein identity ->
          trajectory genuinely adds signal.

mean_TRD  Collapse everything to a 1-dim scalar (sanity check only).

Key comparison for the paper
-----------------------------
mean_TR (static)  vs  Transformer (0.802 +/- 0.019)
  Small gap  -> transformer mostly amplifies static ESM-IF signal
  Large gap  -> transformer extracts temporal information

std_T  vs  mean_TR
  std_T wins  -> motion matters, not just identity
  mean_TR wins -> family/identity signal dominates
"""
from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# GCS helpers
# ---------------------------------------------------------------------------

def _download_csv_if_gcs(path: str) -> str:
    """If path is a gs:// URI, download to /tmp and return local path."""
    if not path.startswith("gs://"):
        return path
    from google.cloud import storage as gcs
    parts = path[5:].split("/", 1)
    bucket_name, blob_path = parts[0], parts[1]
    local = f"/tmp/{blob_path.replace('/', '_')}"
    if not os.path.exists(local):
        print(f"  Downloading CSV from {path}")
        gcs.Client().bucket(bucket_name).blob(blob_path).download_to_filename(local)
    return local


def _load_npy_gcs(gs_uri: str) -> np.ndarray:
    """Stream a single .npy file from GCS into memory."""
    from google.cloud import storage as gcs
    parts = gs_uri[5:].split("/", 1)
    bucket_name, blob_path = parts[0], parts[1]
    buf = io.BytesIO()
    gcs.Client().bucket(bucket_name).blob(blob_path).download_to_file(buf)
    buf.seek(0)
    return np.load(buf)


def load_chunk(filepath: str, root_dir: str, max_frames: int, max_res: int) -> np.ndarray:
    """Load one .npy chunk -> float32 array (T, R, D).

    Works for both local filesystem and gs:// root directories.

    The CSV filepath column contains bare filenames like
    'chunk_Foo_1.npy' with no subdirectory prefix. Chunks are stored
    under root_dir/train/ and root_dir/test/, so we try both.
    """
    root = root_dir.rstrip("/")
    fname = filepath.lstrip("/")

    # Chunks live under train/ or test/ subdirectories.
    # Try those first; fall back to flat root in case layout changes.
    candidates = [f"train/{fname}", f"test/{fname}", fname]

    if root.startswith("gs://"):
        for candidate in candidates:
            try:
                return _load_npy_gcs(f"{root}/{candidate}")
            except Exception:
                continue
        raise FileNotFoundError(
            f"Chunk not found in any subdir of {root}: {fname}"
        )
    else:
        for candidate in candidates:
            path = Path(root) / candidate
            if path.exists():
                arr = np.load(path, mmap_mode="r")[:]
                break
        else:
            raise FileNotFoundError(
                f"Chunk not found in any subdir of {root}: {fname}"
            )
    arr = arr.astype(np.float32)
    if max_frames and arr.shape[0] > max_frames:
        idx = np.sort(np.random.choice(arr.shape[0], max_frames, replace=False))
        arr = arr[idx]
    if max_res and arr.shape[1] > max_res:
        arr = arr[:, :max_res]
    return arr  # (T, R, D)


# ---------------------------------------------------------------------------
# Pooling strategies
# ---------------------------------------------------------------------------

POOLING_STRATEGIES = {
    "mean_TR":        "Mean over frames & residues -> 512-dim (static summary)",
    "first_T":        "First frame only, mean residues -> 512-dim (single snapshot)",
    "last_T":         "Last frame only, mean residues -> 512-dim (end state)",
    "std_T":          "Std over frames, mean residues -> 512-dim (motion magnitude)",
    "mean_TRD":       "Mean over all axes -> 1-dim scalar (sanity check)",
    # Temporal localisation probes
    "early_mean_T":   "Mean of first quarter of frames -> 512-dim (early trajectory)",
    "mid_T":          "Mean of middle third of frames -> 512-dim (mid trajectory)",
    "late_mean_T":    "Mean of last quarter of frames -> 512-dim (late trajectory)",
    "late_vs_early":  "Late-quarter mean minus early-quarter mean -> 512-dim (trajectory drift)",
    # Trajectory fraction sweep — random N frames (order preserved)
    # Answers: how many MD snapshots are needed to classify conformational state?
    "frac_05pct":  "Random  5% of frames (~3/64), mean residues -> 512-dim",
    "frac_10pct":  "Random 10% of frames (~6/64), mean residues -> 512-dim",
    "frac_25pct":  "Random 25% of frames (~16/64), mean residues -> 512-dim",
    "frac_50pct":  "Random 50% of frames (~32/64), mean residues -> 512-dim",
    "frac_75pct":  "Random 75% of frames (~48/64), mean residues -> 512-dim",
    # 100% == mean_TR, already run
}


def pool(arr: np.ndarray, strategy: str, **kwargs) -> np.ndarray:
    """Pool (T, R, D) float32 array to a fixed-size feature vector.

    Masks out NaN/zero residues before pooling.
    """
    res_mask = np.isfinite(arr).all(axis=-1)  # (T, R) bool

    if strategy == "mean_TR":
        mask3 = res_mask[:, :, None]
        n = max(mask3.sum(), 1)
        return (arr * mask3).sum(axis=(0, 1)) / n

    elif strategy == "first_T":
        frame = arr[0]
        m = res_mask[0, :, None]
        n = max(m.sum(), 1)
        return (frame * m).sum(axis=0) / n

    elif strategy == "last_T":
        valid_frames = np.where(res_mask.any(axis=1))[0]
        last = valid_frames[-1] if len(valid_frames) else 0
        frame = arr[last]
        m = res_mask[last, :, None]
        n = max(m.sum(), 1)
        return (frame * m).sum(axis=0) / n

    elif strategy == "std_T":
        per_frame = np.zeros((arr.shape[0], arr.shape[2]), dtype=np.float32)
        for t in range(arr.shape[0]):
            m = res_mask[t]
            n = max(m.sum(), 1)
            per_frame[t] = (arr[t] * m[:, None]).sum(axis=0) / n
        return per_frame.std(axis=0)

    elif strategy == "mean_TRD":
        mask3 = res_mask[:, :, None]
        n = max(mask3.sum(), 1)
        return np.array([(arr * mask3).sum() / n], dtype=np.float32)

    elif strategy in ("early_mean_T", "mid_T", "late_mean_T", "late_vs_early"):
        T = arr.shape[0]
        q = max(T // 4, 1)          # quarter length
        third = max(T // 3, 1)      # third length

        def _mean_slice(start: int, end: int) -> np.ndarray:
            """Mean-pool a slice of frames over valid residues."""
            sl_arr  = arr[start:end]              # (t, R, D)
            sl_mask = res_mask[start:end, :, None]  # (t, R, 1)
            n = max(sl_mask.sum(), 1)
            return (sl_arr * sl_mask).sum(axis=(0, 1)) / n

        if strategy == "early_mean_T":
            return _mean_slice(0, q)

        elif strategy == "mid_T":
            mid_start = T // 2 - third // 2
            mid_end   = mid_start + third
            return _mean_slice(mid_start, mid_end)

        elif strategy == "late_mean_T":
            return _mean_slice(T - q, T)

        elif strategy == "late_vs_early":
            late  = _mean_slice(T - q, T)
            early = _mean_slice(0, q)
            return late - early   # signed drift vector

    elif strategy.startswith("frac_"):
        # Parse fraction from strategy name e.g. "frac_25pct" -> 0.25
        # seed is passed in via the extra **kwargs from pool(); defaults to 42.
        pct = int(strategy.split("_")[1].replace("pct", ""))
        frac = pct / 100.0
        T = arr.shape[0]
        n_frames = max(1, round(T * frac))
        # Sample without replacement, preserve temporal order within sample
        rng = np.random.default_rng(seed=kwargs.get("frac_seed", 42))
        idx = np.sort(rng.choice(T, size=n_frames, replace=False))
        sl_arr  = arr[idx]                        # (n_frames, R, D)
        sl_mask = res_mask[idx, :, None]          # (n_frames, R, 1)
        n_valid = max(sl_mask.sum(), 1)
        return (sl_arr * sl_mask).sum(axis=(0, 1)) / n_valid

    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    meta_df: pd.DataFrame,
    root_dir: str,
    strategy: str,
    max_frames: int = 64,
    max_res: int = 300,
    frac_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterate over chunks and pool each to a feature vector.

    Returns:
        X: (N, D) float32 feature matrix
        y: (N,) int labels
    """
    X_list, y_list = [], []
    n = len(meta_df)
    n_skip = 0

    # Diagnostic: show first attempted path to verify GCS layout
    if n > 0:
        _root = root_dir.rstrip('/')
        _first = meta_df.iloc[0]['filepath']
        print(f"  root_dir: {_root}")
        print(f"  sample filepath: {_first!r}")
        print(f"  will try: {_root}/train/{_first}")

    for i, (_, row) in enumerate(meta_df.iterrows()):
        try:
            arr = load_chunk(row["filepath"], root_dir, max_frames, max_res)
            feat = pool(arr, strategy, frac_seed=frac_seed)
            X_list.append(feat)
            y_list.append(int(row["y"]))
        except Exception as e:
            n_skip += 1
            if n_skip <= 5:
                print(f"\n  Skip[{n_skip}]: {row['filepath']} -- {e}")
            elif n_skip == 6:
                print("  (further skip messages suppressed)")
            continue

        done = len(X_list)
        if done % 100 == 0 or done == n - n_skip:
            print(f"  {done}/{n}", end="\r", flush=True)

    print(f"  {len(X_list)}/{n} loaded" + (f"  ({n_skip} skipped)" if n_skip else ""))
    if not X_list:
        raise RuntimeError(
            f"No chunks loaded from {root_dir!r}. "
            "Check filepath values match GCS layout."
        )
    return np.stack(X_list).astype(np.float32), np.array(y_list, dtype=int)


# ---------------------------------------------------------------------------
# Probe fitting
# ---------------------------------------------------------------------------

def fit_probe_family(
    X_train: np.ndarray,
    fam_train: np.ndarray,
    X_test: np.ndarray,
    fam_test: np.ndarray,
    C: float = 1.0,
) -> dict:
    """Fit multiclass logistic regression to predict GPCR family.

    Uses macro-averaged accuracy and per-class accuracy as metrics.
    AUROC is not reported (multiclass OvR would be noisy with small families).
    """
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test  = np.nan_to_num(X_test,  nan=0.0, posinf=0.0, neginf=0.0)

    from sklearn.preprocessing import LabelEncoder
    # Fit encoder on the union of train+test families so test-only
    # families (e.g. Free_Fatty_Acid in the family holdout) don't
    # cause unseen-label errors. The classifier is still trained only
    # on train data; we just need consistent integer encoding.
    le = LabelEncoder()
    all_families = np.concatenate([fam_train, fam_test])
    le.fit(all_families)
    y_tr = le.transform(fam_train)
    y_te = le.transform(fam_test)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        solver='lbfgs',
        multi_class='multinomial',
        random_state=42,
    )
    clf.fit(X_tr_sc, y_tr)

    acc = clf.score(X_te_sc, y_te)
    n_classes = len(le.classes_)
    baseline = 1.0 / n_classes  # random baseline for balanced classes
    majority_baseline = max(
        np.bincount(y_te) / len(y_te)
    )

    return {
        "accuracy":        acc,
        "baseline_random": round(baseline, 4),
        "baseline_majority": round(float(majority_baseline), 4),
        "n_classes":       n_classes,
        "n_train":         len(fam_train),
        "n_test":          len(fam_test),
        "classes":         list(le.classes_),
    }


def fit_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
) -> dict:
    """Fit logistic regression and return AUROC and accuracy."""
    # Replace inf/nan with 0 before scaling.
    # These arise from std_T on constant frames or extreme outlier chunks.
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test  = np.nan_to_num(X_test,  nan=0.0, posinf=0.0, neginf=0.0)

    n_bad_train = int((~np.isfinite(X_train)).sum())
    n_bad_test  = int((~np.isfinite(X_test)).sum())
    if n_bad_train + n_bad_test > 0:
        print(f"  Warning: replaced {n_bad_train} bad train values "
              f"and {n_bad_test} bad test values with 0")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_tr_sc, y_train)

    proba = clf.predict_proba(X_te_sc)[:, 1]
    auc = roc_auc_score(y_test, proba)
    acc = clf.score(X_te_sc, y_test)

    return {
        "auc": auc,
        "accuracy": acc,
        "baseline_acc": max(float(y_test.mean()), 1 - float(y_test.mean())),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "pos_frac_train": float(y_train.mean()),
        "pos_frac_test": float(y_test.mean()),
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_results(results_df: pd.DataFrame, output: str) -> None:
    """Save results CSV to local path or gs:// URI."""
    if output.startswith("gs://"):
        from google.cloud import storage as gcs
        parts = output[5:].split("/", 1)
        bucket_name, blob_path = parts[0], parts[1]
        buf = io.StringIO()
        results_df.to_csv(buf, index=False)
        gcs.Client().bucket(bucket_name).blob(blob_path).upload_from_string(
            buf.getvalue(), content_type="text/csv"
        )
        print(f"Results saved to {output}")
    else:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(out_path, index=False)
        print(f"Results saved to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SPLIT_SUFFIXES = {
    "protein_holdout": ("protein_holdout_train", "protein_holdout_test"),
    "family_holdout":  ("family_holdout_train",  "family_holdout_test"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linear probe on ESM-IF embeddings")
    p.add_argument("--csv", required=True,
                   help="Path or gs:// URI to master CSV (gpcrmd_v2.csv)")
    p.add_argument("--root-dir", required=True,
                   help="Root dir (local or gs://) containing .npy chunk files")
    p.add_argument("--split", nargs="+", default=["protein_holdout"],
                   choices=list(SPLIT_SUFFIXES.keys()),
                   help="Split(s) to evaluate")
    p.add_argument("--strategies", nargs="+",
                   default=list(POOLING_STRATEGIES.keys()),
                   choices=list(POOLING_STRATEGIES.keys()),
                   help="Pooling strategies to run")
    p.add_argument("--max-frames", type=int, default=64)
    p.add_argument("--max-res", type=int, default=300)
    p.add_argument("--C", type=float, default=1.0,
                   help="LR regularisation -- try 0.01, 0.1, 1.0, 10.0")
    p.add_argument("--frac-seed", type=int, default=42,
                   help="RNG seed for frac_* random frame sampling")
    p.add_argument("--output", default=None,
                   help="Path or gs:// URI to save results CSV")
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    print(f"\n{'='*60}")
    print("ESM-IF Linear Probe")
    print(f"{'='*60}")
    print(f"CSV:        {args.csv}")
    print(f"Root dir:   {args.root_dir}")
    print(f"Splits:     {args.split}")
    print(f"Strategies: {args.strategies}")
    print(f"C:          {args.C}")
    print(f"Frac seed:  {args.frac_seed}")
    print()

    csv_path = _download_csv_if_gcs(args.csv)
    df = pd.read_csv(csv_path)

    # Extract family from traj_id for Probe B (family classification).
    # Family is encoded in the traj_id prefix using the same logic as
    # the split generation script. We use the family_holdout_split column
    # if present, otherwise derive it from traj_id.
    has_family_col = 'family_holdout_split' in df.columns
    if not has_family_col:
        print("  Note: no family column found -- family probe will be skipped.")

    all_results = []
    family_results = []

    for split_name in args.split:
        train_split, test_split = SPLIT_SUFFIXES[split_name]
        split_col_name = "family_holdout_split" if split_name == "family_holdout" else "split"
        train_df = df[df[split_col_name] == train_split].reset_index(drop=True)
        test_df  = df[df[split_col_name] == test_split].reset_index(drop=True)

        print(f"\n{'─'*60}")
        print(f"Split: {split_name}")
        print(f"  Train: {len(train_df)} chunks  "
              f"({train_df['y'].mean():.1%} multi-state)")
        print(f"  Test:  {len(test_df)} chunks  "
              f"({test_df['y'].mean():.1%} multi-state)")

        for strategy in args.strategies:
            print(f"\n  -- Strategy: {strategy}")
            print(f"     {POOLING_STRATEGIES[strategy]}")

            t0 = time.time()

            print("  Extracting train features...")
            X_train, y_train = extract_features(
                train_df, args.root_dir, strategy,
                max_frames=args.max_frames, max_res=args.max_res,
                frac_seed=args.frac_seed,
            )
            print("  Extracting test features...")
            X_test, y_test = extract_features(
                test_df, args.root_dir, strategy,
                max_frames=args.max_frames, max_res=args.max_res,
                frac_seed=args.frac_seed,
            )

            # --- Multi-state probe ---
            metrics = fit_probe(X_train, y_train, X_test, y_test, C=args.C)
            elapsed = time.time() - t0

            print(f"\n  AUROC:    {metrics['auc']:.4f}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}  "
                  f"(majority baseline: {metrics['baseline_acc']:.4f})")
            print(f"  Time:     {elapsed:.0f}s")

            all_results.append({
                "split":          split_name,
                "strategy":       strategy,
                "auroc":          round(metrics["auc"], 4),
                "accuracy":       round(metrics["accuracy"], 4),
                "baseline_acc":   round(metrics["baseline_acc"], 4),
                "n_train":        metrics["n_train"],
                "n_test":         metrics["n_test"],
                "pos_frac_train": round(metrics["pos_frac_train"], 3),
                "pos_frac_test":  round(metrics["pos_frac_test"], 3),
                "C":              args.C,
                "frac_seed":      args.frac_seed,
                "elapsed_s":      round(elapsed, 1),
            })

            # --- Family classification probe (Probe B) ---
            # Reuses the same X already extracted above -- no extra GCS reads.
            if has_family_col:
                fam_col = 'family_holdout_split'
                # Derive family label from the split value, e.g.
                # 'family_holdout_train' -> need actual family name.
                # The family name is in traj_id; we stored it in a
                # helper column if available, otherwise skip.
                if 'family' in train_df.columns:
                    fam_train = train_df['family'].values
                    fam_test  = test_df['family'].values
                    # Only keep rows where family is known
                    tr_mask = pd.notna(fam_train)
                    te_mask = pd.notna(fam_test)
                    if tr_mask.sum() > 10 and te_mask.sum() > 10:
                        try:
                            fam_metrics = fit_probe_family(
                                X_train[tr_mask], fam_train[tr_mask],
                                X_test[te_mask],  fam_test[te_mask],
                                C=args.C,
                            )
                            print(f"\n  Family classification (Probe B):")
                            print(f"    Accuracy: {fam_metrics['accuracy']:.4f}  "
                                  f"(random baseline: {fam_metrics['baseline_random']:.4f}, "
                                  f"majority: {fam_metrics['baseline_majority']:.4f})")
                            print(f"    N families: {fam_metrics['n_classes']}")
                            family_results.append({
                                "split":             split_name,
                                "strategy":          strategy,
                                "family_acc":        round(fam_metrics['accuracy'], 4),
                                "baseline_random":   fam_metrics['baseline_random'],
                                "baseline_majority": fam_metrics['baseline_majority'],
                                "n_families":        fam_metrics['n_classes'],
                                "n_train":           int(tr_mask.sum()),
                                "n_test":            int(te_mask.sum()),
                            })
                        except Exception as fam_e:
                            print(f"\n  Family probe failed: {fam_e} -- skipping")

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    results_df = pd.DataFrame(all_results)
    print(results_df[["split", "strategy", "auroc", "accuracy"]].to_string(index=False))

    print(f"\nTransformer (for reference):")
    print(f"  protein_holdout  AUROC: 0.802 +/- 0.019  (seeds 2, 3, 42)")
    print(f"  family_holdout   AUROC: ~0.50             (chance)")

    if family_results:
        print(f"\n{'='*60}")
        print("FAMILY CLASSIFICATION PROBE (Probe B)")
        print(f"{'='*60}")
        fam_df = pd.DataFrame(family_results)
        print(fam_df[["split", "strategy", "family_acc",
                      "baseline_random", "baseline_majority",
                      "n_families"]].to_string(index=False))
        print(f"\nFAMILY RESULTS CSV:")
        print(fam_df.to_csv(index=False))

    # Always print full CSV to stdout so results are captured in logs
    # even if GCS write fails due to permissions.
    print(f"\n{'='*60}")
    print("RESULTS CSV (copy from logs if GCS write fails):")
    print(f"{'='*60}")
    print(results_df.to_csv(index=False))

    if args.output:
        try:
            save_results(results_df, args.output)
        except Exception as e:
            print(f"Warning: could not save to {args.output}: {e}")
            print("Results are printed above — copy from logs.")

    print()


if __name__ == "__main__":
    main(parse_args())