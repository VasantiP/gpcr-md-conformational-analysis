#!/usr/bin/env python3
"""
Submit multiple Vertex AI Custom Training Jobs in parallel.

Uses Google's pre-built PyTorch containers — no Docker build required.
Code is synced from GCS at job startup, so just run --sync-code before
submitting whenever your code changes.

Usage:
    # Sync code to GCS (run whenever code changes)
    python jobs/submit_jobs.py --sync-code

    # Dry run — print what would be submitted without actually submitting
    python jobs/submit_jobs.py --experiment seed_sweep --dry-run

    # Submit seed sweep (3 jobs run simultaneously)
    python jobs/submit_jobs.py --experiment seed_sweep

    # Sync code and immediately submit
    python jobs/submit_jobs.py --sync-code --experiment seed_sweep

    # List running jobs
    python jobs/submit_jobs.py --list

Requirements:
    pip install google-cloud-aiplatform
    gcloud auth application-default login

No Docker required — uses Google's pre-built PyTorch + CUDA containers.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration — fill these in before submitting
# ---------------------------------------------------------------------------

PROJECT_ID = ""  # set your GCP project ID here (or via gcloud config set project)
REGION     = "us-central1"
BUCKET     = "cs229-central"
WANDB_KEY  = ""   # or set WANDB_API_KEY env var

# Google's pre-built PyTorch 2.0 + CUDA 11.8 + Python 3.10 container.
# No Docker build needed — Google maintains this image.
# Full list: https://cloud.google.com/vertex-ai/docs/training/pre-built-containers
# PREBUILT_IMAGE = "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-0.py310:latest"
PREBUILT_IMAGE = "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-2.py310:latest"

# MACHINE_TYPE      = "n1-standard-8"
# ACCELERATOR_TYPE  = "NVIDIA_TESLA_T4"
MACHINE_TYPE      = "n1-standard-8"
ACCELERATOR_TYPE  = "NVIDIA_TESLA_T4"
ACCELERATOR_COUNT = 1

# GCS path where your code is stored — updated by --sync-code
CODE_URI = f"gs://{BUCKET}/code"

# Extra pip packages to install at job startup.
# lightning and wandb are fast. mamba-ssm builds from source (~5 min).
# Remove mamba-ssm if you're only running Transformer experiments.
EXTRA_PACKAGES = [
    "lightning==2.1.4",  # pinned — newer versions pull PyTorch that needs driver >12.0
    "wandb>=0.16.0",
    "mambapy",          # pure PyTorch Mamba — no CUDA build needed
    "protobuf<5",  # avoid protobuf 5.0.0+ which breaks lightning 2.4.0 (
    # "mamba-ssm",      # uncomment for optimised CUDA Mamba (~5 min build)
    # "causal-conv1d",  # required by mamba-ssm
]


# ---------------------------------------------------------------------------
# Startup script
# ---------------------------------------------------------------------------

def _startup_script(train_args: list[str]) -> str:
    """Generate the bash startup script that runs inside the container.

    Steps:
        1. Install extra Python packages not in the pre-built image
        2. Download code from GCS to local disk
        3. Run training
    """
    packages  = " ".join(f'"{p}"' for p in EXTRA_PACKAGES)
    train_cmd = "python train.py " + " ".join(train_args)

    return f"""set -e

echo "=== Installing extra packages ==="
pip install --quiet {packages}

echo "=== Removing torch_xla if present (prevents SIGSEGV on T4) ==="
pip uninstall -y torch_xla 2>/dev/null || true

echo "=== Downloading code from GCS ==="
mkdir -p /app
gsutil -m cp -r {CODE_URI}/* /app/
cd /app

echo "=== Starting training ==="
{train_cmd}""".strip()


# ---------------------------------------------------------------------------
# Job spec builder
# ---------------------------------------------------------------------------

def make_job(
    name: str,
    config: str,
    seed: int,
    extra_args: list[str] | None = None,
    csv: str | None = None,
) -> dict:
    """Build a Vertex AI Custom Job spec using the pre-built container."""
    csv_path = csv or f"gs://{BUCKET}/data/metadata/gpcrmd_v2.csv"
    train_args = [
        f"--config={config}",
        f"--seed={seed}",
        f"--run-name={name}",
        f"--output-dir=gs://{BUCKET}/checkpoints",
        f"--local-cache-dir=/tmp/chunk_cache",
        f"--csv={csv_path}",
        f"--root-dir=gs://{BUCKET}/data/raw_esmif_chunks",
    ]
    if extra_args:
        train_args.extend(extra_args)

    # The config file passed to --config contains only workerPoolSpecs.
    # displayName is passed separately as --display-name CLI flag.
    return {
        "display_name": name,   # used by submit_job, not written to config file
        "worker_pool_specs": [{
            "machineSpec": {
                "machineType": MACHINE_TYPE,
                "acceleratorType": ACCELERATOR_TYPE,
                "acceleratorCount": ACCELERATOR_COUNT,
            },
            "diskSpec": {
                "bootDiskType": "pd-ssd",
                "bootDiskSizeGb": 700,  # dataset ~245GB + OS/packages overhead
            },
            "replicaCount": 1,
            # "disk_spec": {
            #     "boot_disk_type": "pd-ssd",   # SSD helps the npy random reads too
            #     "boot_disk_size_gb": 700,      # or more — see sizing below
            # },
            "containerSpec": {
                "imageUri": PREBUILT_IMAGE,
                "command": ["bash", "-c"],
                "args":    [_startup_script(train_args)],
                "env": [
                    {"name": "WANDB_API_KEY",   "value": WANDB_KEY},
                    {"name": "PYTHONUNBUFFERED", "value": "1"},
                ],
            },
        }],
    }


# ---------------------------------------------------------------------------
# Probe job builder  (CPU-only, no GPU required)
# ---------------------------------------------------------------------------

# CPU machine — cheap and sufficient for sklearn logistic regression
CPU_MACHINE_TYPE = "n1-standard-8"
# Pre-built CPU image (same Python 3.10 env, no CUDA)
CPU_IMAGE = "us-docker.pkg.dev/vertex-ai/training/sklearn-cpu.1-0:latest"

def _eval_startup_script(eval_args: list[str]) -> str:
    """Startup script for inference-only evaluation jobs."""
    packages  = " ".join(f'"{p}"' for p in EXTRA_PACKAGES)
    eval_cmd  = "python evaluate.py " + " ".join(eval_args)

    return f"""set -e

echo "=== Installing extra packages ==="
pip install --quiet {packages}

echo "=== Removing torch_xla if present ==="
pip uninstall -y torch_xla 2>/dev/null || true

echo "=== Downloading code from GCS ==="
mkdir -p /app
gsutil -m cp -r {CODE_URI}/* /app/
cd /app

echo "=== Running evaluation ==="
{eval_cmd}""".strip()


def make_eval_job(name: str, checkpoint: str, config: str,
                  extra_args: list[str] | None = None) -> dict:
    """Build a Vertex AI job for inference-only evaluation (no training)."""
    eval_args = [
        f"--checkpoint={checkpoint}",
        f"--config={config}",
        f"--csv=gs://{BUCKET}/data/metadata/gpcrmd_v2.csv",
        f"--root-dir=gs://{BUCKET}/data/raw_esmif_chunks",
        f"--save-metrics=gs://{BUCKET}/eval_results/{name}.json",
    ]
    if extra_args:
        eval_args.extend(extra_args)

    return {
        "display_name": name,
        "worker_pool_specs": [{
            "machineSpec": {
                "machineType": MACHINE_TYPE,
                "acceleratorType": ACCELERATOR_TYPE,
                "acceleratorCount": ACCELERATOR_COUNT,
            },
            "diskSpec": {
                "bootDiskType": "pd-ssd",
                "bootDiskSizeGb": 700,
            },
            "replicaCount": 1,
            "containerSpec": {
                "imageUri": PREBUILT_IMAGE,
                "command": ["bash", "-c"],
                "args":    [_eval_startup_script(eval_args)],
                "env": [
                    {"name": "WANDB_API_KEY",   "value": WANDB_KEY},
                    {"name": "PYTHONUNBUFFERED", "value": "1"},
                ],
            },
        }],
    }

def _probe_startup_script(probe_args: list[str]) -> str:
    packages  = " ".join(f'"{p}"' for p in EXTRA_PACKAGES)
    probe_cmd = "python probe_esmif.py " + " ".join(probe_args)
    return f"""set -e

echo "=== Installing extra packages ==="
pip install --quiet {packages}

echo "=== Downloading code from GCS ==="
mkdir -p /app
gsutil -m cp -r {CODE_URI}/* /app/
cd /app

echo "=== Running linear probe ==="
{probe_cmd}""".strip()


def make_probe_job(name: str, split: str,
                   strategies: list[str] | None = None,
                   frac_seed: int = 42) -> dict:
    """Build a CPU-only Vertex AI job for the linear probe.

    strategies: list of pooling strategy names to run. If None, uses the
                default temporal localisation set defined below.
    frac_seed:  RNG seed for frac_* random frame sampling.
    """
    default_strategies = [
        "last_T", "early_mean_T", "mid_T", "late_mean_T", "late_vs_early",
    ]
    strats = strategies if strategies is not None else default_strategies
    probe_args = [
        f"--csv=gs://{BUCKET}/data/metadata/gpcrmd_v2.csv",
        f"--root-dir=gs://{BUCKET}/data/raw_esmif_chunks",
        f"--split={split}",
        f"--output=gs://{BUCKET}/probe_results/{name}.csv",
        f"--frac-seed={frac_seed}",
        "--strategies", *strats,
    ]
    return {
        "display_name": name,
        "worker_pool_specs": [{
            "machineSpec": {
                "machineType": CPU_MACHINE_TYPE,
                # No acceleratorType — CPU only
            },
            "replicaCount": 1,
            "containerSpec": {
                "imageUri": CPU_IMAGE,
                "command": ["bash", "-c"],
                "args":    [_probe_startup_script(probe_args)],
                "env": [
                    {"name": "PYTHONUNBUFFERED", "value": "1"},
                ],
            },
        }],
    }


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------

EXPERIMENTS: dict[str, list[dict]] = {
    # Embedding variance diagnostic — CPU, samples 200 chunks, ~15 min
    "diagnose": [{
        "display_name": "embedding_variance_diagnostic",
        "worker_pool_specs": [{
            "machineSpec": {"machineType": CPU_MACHINE_TYPE},
            "replicaCount": 1,
            "containerSpec": {
                "imageUri": CPU_IMAGE,
                "command": ["bash", "-c"],
                "args": [f"""set -e
echo "=== Installing packages ==="
pip install --quiet "google-cloud-storage"

echo "=== Downloading code ==="
mkdir -p /app
gsutil -m cp -r {CODE_URI}/* /app/
cd /app

echo "=== Running diagnostic ==="
python probes/diagnose_embedding_variance.py \\
  --csv=gs://{BUCKET}/data/metadata/gpcrmd_v2.csv \\
  --root-dir=gs://{BUCKET}/data/raw_esmif_chunks \\
  --n-chunks=200 \\
  --output=gs://{BUCKET}/diagnostics/embedding_variance.json""".strip()],
                "env": [{"name": "PYTHONUNBUFFERED", "value": "1"}],
            },
        }],
    }],

    # GPCRmd v2 bulk download — 4 parallel CPU workers, streams to GCS
    # Scrapes each simulation's report page to discover file URLs,
    # then downloads topology + 3 trajectory replicates per simulation.
    # Each worker handles ~48 simulations (190 apo / 4 workers).
    # Set GPCRMD_USER and GPCRMD_PASS before submitting.
    "download_gpcrmd": [
        {
            "display_name": f"download_gpcrmd_worker{w}",
            "worker_pool_specs": [{
                "machineSpec": {"machineType": CPU_MACHINE_TYPE},
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": CPU_IMAGE,
                    "command": ["bash", "-c"],
                    "args": [f"""set -e
echo "=== Installing packages ==="
pip install --quiet requests google-cloud-storage pandas

echo "=== Downloading code and manifest ==="
mkdir -p /app
gsutil -m cp -r {CODE_URI}/* /app/
gsutil cp gs://{BUCKET}/data/metadata/gpcrmd_v2_manifest.csv /app/
cd /app

echo "=== Starting download worker {w}/4 ==="
python scripts/download_gpcrmd_v2.py \\
  --gcs-bucket={BUCKET} \\
  --gcs-prefix=data/gpcrmd_v2_raw \\
  --manifest=gpcrmd_v2_manifest.csv \\
  --form=apo \\
  --files-to-get=topology,trajectory \\
  --worker-id={w} \\
  --n-workers=4 \\
  --delay=1.0 \\
  --skip-done
""".strip()],
                    "env": [
                        {"name": "GPCRMD_USER",      "value": "YOUR_GPCRMD_EMAIL"},
                        {"name": "GPCRMD_PASS",      "value": "YOUR_GPCRMD_PASSWORD"},
                        {"name": "PYTHONUNBUFFERED", "value": "1"},
                    ],
                },
            }],
        }
        for w in range(4)
    ],

    # Smoke test — 1 train+val batch, exits in ~5 minutes.
    # Use to verify config/data/checkpoint plumbing before a full run.
    "smoke_test": [
#        make_job("smoke_test", "configs/transformer.yaml", seed=42, extra_args=["--fast-dev-run"]),
        make_job("smoke_test", "configs/transformer.yaml", seed=42, extra_args=["--epochs", "1"])
    ],

    # Seed sweep — run same config with 3 seeds to measure variance
    "seed_sweep": [
        make_job("transformer_seed42", "configs/transformer.yaml", seed=42),
        make_job("transformer_seed2",  "configs/transformer.yaml", seed=2),
        make_job("transformer_seed3",  "configs/transformer.yaml", seed=3),
    ],

    # Extended seed sweep — 5 seeds for transformer (paper robustness)
    "seed_sweep_extended": [
        make_job("transformer_seed1",  "configs/transformer.yaml", seed=1),
        make_job("transformer_seed5",  "configs/transformer.yaml", seed=5),
    ],

    # Alternate protein holdout splits — 3 seeds each
    # Tests robustness to protein assignment variation
    # Uses same transformer.yaml config, overrides --split via extra_args
    "split_robustness": [
        make_job("transformer_s7_seed2",   "configs/transformer.yaml", seed=2,
                 extra_args=["--split=protein_holdout_s7"]),
        # make_job("transformer_s7_seed3",   "configs/transformer.yaml", seed=3,
        #          extra_args=["--split=protein_holdout_s7"]),
        # make_job("transformer_s7_seed42",  "configs/transformer.yaml", seed=42,
        #          extra_args=["--split=protein_holdout_s7"]),
        # make_job("transformer_s13_seed2",  "configs/transformer.yaml", seed=2,
        #          extra_args=["--split=protein_holdout_s13"]),
        make_job("transformer_s13_seed3",  "configs/transformer.yaml", seed=3,
                 extra_args=["--split=protein_holdout_s13"]),
        # make_job("transformer_s13_seed42", "configs/transformer.yaml", seed=42,
        #          extra_args=["--split=protein_holdout_s13"]),
    ],
    # ALiBi vs positional embedding ablation
    "ablation": [
        make_job("transformer_alibi",  "configs/transformer.yaml",        seed=42),
        make_job("transformer_posemb", "configs/transformer_posemb.yaml", seed=42),
    ],

    # Family holdout evaluation
    "family_holdout": [
        make_job("transformer_family_s42", "configs/transformer_family_holdout.yaml", seed=42),
        make_job("transformer_family_s2",  "configs/transformer_family_holdout.yaml", seed=2),
    ],
    
    # -----------------------------------------------------------------------
    # Frame permutation experiments
    # Tests whether temporal ordering is necessary for performance.
    #
    # Three conditions:
    #   Condition 1 (baseline):  ordered train → ordered test  [already done: 0.802 ± 0.019]
    #   Condition 2 (inference): ordered train → shuffled test [eval existing checkpoint]
    #   Condition 3 (critical):  shuffled train → shuffled test
    #
    # If Condition 3 ≈ Condition 1:
    #   ordering is not necessary; signal comes from frame distribution, not sequence.
    # If Condition 3 << Condition 1:
    #   temporal ordering contributes meaningfully to performance.
    # -----------------------------------------------------------------------

    # Save per-chunk transformer scores for residual analysis
    # Uses seed3 checkpoint (best single seed, AUROC 0.812)
    "save_preds": [
        #cs229-central/checkpoints/transformer_seed1/best-epoch=07-val/auc=0.7329.ckpt
        #cs229-central/checkpoints/transformer_seed5/best-epoch=06-val/auc=0.6225.ckpt
        # make_eval_job(
        #     name       = "transformer_seed3_preds",
        #     checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed3/best-epoch=18-val/auc=0.8183.ckpt",
        #     config     = "configs/transformer.yaml",
        #     extra_args = [f"--save-preds=gs://{BUCKET}/eval_results/transformer_seed3_preds.csv"],
        # ),
        make_eval_job(
            name       = "transformer_seed1_preds",
            checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed1/best-epoch=07-val/auc=0.7329.ckpt",
            config     = "configs/transformer.yaml",
            extra_args = [f"--save-preds=gs://{BUCKET}/eval_results/transformer_seed1_preds.csv"],
        ),
        make_eval_job(
            name       = "transformer_seed2_preds",
            checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed2/best-epoch=17-val/auc=0.8079.ckpt",
            config     = "configs/transformer.yaml",
            extra_args = [f"--save-preds=gs://{BUCKET}/eval_results/transformer_seed2_preds.csv"],
        ),
        make_eval_job(
            name       = "transformer_seed5_preds",
            checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed5/best-epoch=06-val/auc=0.6225.ckpt",
            config     = "configs/transformer.yaml",
            extra_args = [f"--save-preds=gs://{BUCKET}/eval_results/transformer_seed5_preds.csv"],
        ),
        make_eval_job(
            name       = "transformer_seed42_preds",
            checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed42/best-epoch=10-val/auc=0.7813.ckpt",
            config     = "configs/transformer.yaml",
            extra_args = [f"--save-preds=gs://{BUCKET}/eval_results/transformer_seed42_preds.csv"],
        ),
    ],

    # Condition 2: eval existing seed3 checkpoint on shuffled test data
    "permute_inference": [
        make_eval_job(
            name       = "shuffle_inference_seed3",
            checkpoint = f"gs://{BUCKET}/checkpoints/transformer_seed3/best-epoch=18-val/auc=0.8183.ckpt",
            config     = "configs/transformer_shuffle_frames.yaml",
        ),
    ],

    # Condition 3: train on shuffled frames (3 seeds for robustness)
    "permute_frames": [
        make_job("shuffle_train_seed2",  "configs/transformer_shuffle_frames.yaml", seed=2),
        make_job("shuffle_train_seed3",  "configs/transformer_shuffle_frames.yaml", seed=3),
        make_job("shuffle_train_seed42", "configs/transformer_shuffle_frames.yaml", seed=42),
    ],

    # Extended shuffled frames — 5 seeds
    "permute_frames_extended": [
        make_job("shuffle_train_seed1",  "configs/transformer_shuffle_frames.yaml", seed=1),
        make_job("shuffle_train_seed5",  "configs/transformer_shuffle_frames.yaml", seed=5),
    ],


    # Aminergic family-specialised models
    # Option A: protein holdout within aminergic subset (3 seeds)
    "aminergic_protein": [
        make_job("aminergic_protein_seed2",  "configs/transformer_aminergic_protein.yaml", seed=2,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
        make_job("aminergic_protein_seed3",  "configs/transformer_aminergic_protein.yaml", seed=3,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
        make_job("aminergic_protein_seed42", "configs/transformer_aminergic_protein.yaml", seed=42,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
    ],

    # Option B: Opioid held out entirely (3 seeds)
    "aminergic_opioid": [
        make_job("aminergic_opioid_seed1",   "configs/transformer_aminergic_opioid.yaml", seed=1,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
        make_job("aminergic_opioid_seed5",   "configs/transformer_aminergic_opioid.yaml", seed=5,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
        make_job("aminergic_opioid_seed41",  "configs/transformer_aminergic_opioid.yaml", seed=41,
                 csv=f"gs://{BUCKET}/data/metadata/gpcrmd_aminergic.csv"),
    ],

    # Mamba vs Transformer comparison (fair — same data settings, 3 seeds)
    "mamba_seed_sweep": [
        make_job("mamba_seed2",  "configs/mamba.yaml", seed=2),
        make_job("mamba_seed3",  "configs/mamba.yaml", seed=3),
        make_job("mamba_seed42", "configs/mamba.yaml", seed=42),
    ],

    # Extended Mamba seed sweep — 5 seeds
    "mamba_seed_sweep_extended": [
        make_job("mamba_seed1",  "configs/mamba.yaml", seed=1),
        make_job("mamba_seed5",  "configs/mamba.yaml", seed=5),
    ],

    # Mamba vs Transformer comparison
    "model_comparison": [
        make_job("transformer_s42", "configs/transformer.yaml", seed=42),
        make_job("mamba_s42",       "configs/mamba.yaml",       seed=42),
    ],

    # Trajectory fraction sweep — how many frames are needed?
    # Random N% of frames per chunk, fixed seed for reproducibility.
    # Run on protein_holdout only (family holdout can be added later).
    "probe_fraction": [
        make_probe_job("probe_fraction_protein", split="protein_holdout",
                       strategies=["frac_05pct", "frac_10pct", "frac_25pct",
                                   "frac_50pct", "frac_75pct"]),
    ],

    # frac_25pct seed sweep — verify 0.741 result is robust across RNG seeds.
    # Three jobs run in parallel, each with a different frac_seed.
    "probe_frac25_seeds": [
        make_probe_job("probe_frac25_seed1", split="protein_holdout",
                       strategies=["frac_25pct"], frac_seed=1),
        make_probe_job("probe_frac25_seed2", split="protein_holdout",
                       strategies=["frac_25pct"], frac_seed=2),
        make_probe_job("probe_frac25_seed3", split="protein_holdout",
                       strategies=["frac_25pct"], frac_seed=3),
    ],

    # Linear probe — temporal localisation strategies
    "probe": [
        make_probe_job("probe_protein_holdout", split="protein_holdout"),
        make_probe_job("probe_family_holdout",  split="family_holdout"),
    ],
}


# ---------------------------------------------------------------------------
# Code sync
# ---------------------------------------------------------------------------

def sync_code(dry_run: bool = False) -> None:
    """Sync local repo code to GCS so jobs can download it at startup.

    Excludes: .git, __pycache__, *.pyc, data/, results/, notebooks/
    Run this whenever your code changes before submitting jobs.
    """
    # gsutil -x uses regex, not glob patterns
    exclude_regex = "|".join([
        r"\.git/.*",
        r".*/__pycache__/.*",
        r".*\.pyc$",
        r"^data/.*",
        r"^results/.*",
        r"^notebooks/.*",
        r".*\.egg-info/.*",
        r"^backup/.*",
        r"^wandb/.*",
        r"^lightning_logs/.*",
        r".*\.log$",
        r".*\.coverage.*",
        r"get-docker\.sh",
        r"setup\.py",
        r"tea_debug.*",
    ])
    cmd = ["gsutil", "-m", "rsync", "-r", "-d", "-x", exclude_regex, ".", CODE_URI]

    print(f"Syncing code to {CODE_URI} ...")
    if dry_run:
        print(f"  [dry-run] Would run: {' '.join(cmd)}")
        return

    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"  Synced to {CODE_URI}")
    else:
        print("  ERROR: gsutil rsync failed")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Job submission
# ---------------------------------------------------------------------------

def submit_job(job_spec: dict, dry_run: bool = False) -> str | None:
    """Submit one job via gcloud CLI. Returns job ID or None if dry run."""
    import json
    import tempfile
    import os

    name = job_spec["display_name"]

    if dry_run:
        script = job_spec["worker_pool_specs"][0]["containerSpec"]["args"][0]
        print(f"  [dry-run] {name}")
        for line in script.splitlines():
            if "python" in line:
                print(f"    {line.strip()}")
        return None

    # Write only the worker pool spec to the config file
    config_body = {"workerPoolSpecs": job_spec["worker_pool_specs"]}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        import yaml as _yaml
        _yaml.dump(config_body, f, default_flow_style=False)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [
                "gcloud", "ai", "custom-jobs", "create",
                f"--display-name={name}",
                f"--region={REGION}",
                f"--project={PROJECT_ID}",
                f"--config={tmp_path}",
                "--format=value(name)",
            ],
            capture_output=True, text=True, check=True,
        )
        job_id = result.stdout.strip()
        print(f"  Submitted: {name}  →  {job_id}")
        return job_id
    except subprocess.CalledProcessError as e:
        print(f"  ERROR submitting {name}: {e.stderr}")
        return None
    finally:
        os.unlink(tmp_path)


def list_jobs() -> None:
    """List recent custom jobs in the project."""
    subprocess.run([
        "gcloud", "ai", "custom-jobs", "list",
        f"--region={REGION}",
        f"--project={PROJECT_ID}",
        "--format=table(displayName, state, createTime)",
    ])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    if args.list:
        list_jobs()
        return

    if args.sync_code:
        sync_code(dry_run=args.dry_run)
        if not args.experiment:
            return

    if not args.experiment:
        print("Specify --experiment, --sync-code, or --list")
        print(f"Available experiments: {sorted(EXPERIMENTS.keys())}")
        sys.exit(1)

    if args.experiment not in EXPERIMENTS:
        print(f"Unknown experiment: {args.experiment!r}")
        print(f"Available: {sorted(EXPERIMENTS.keys())}")
        sys.exit(1)

    jobs    = EXPERIMENTS[args.experiment]
    dry_run = args.dry_run

    print(f"\nSubmitting {len(jobs)} jobs for experiment: {args.experiment}")
    if dry_run:
        print("(dry run — not actually submitting)\n")

    job_ids = []
    for job in jobs:
        job_id = submit_job(job, dry_run=dry_run)
        if job_id:
            job_ids.append(job_id)

    if job_ids:
        print(f"\n{len(job_ids)} jobs submitted.")
        print("Monitor at: https://console.cloud.google.com/vertex-ai/training/custom-jobs")
        print(f"Or via CLI: gcloud ai custom-jobs list --region={REGION}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Submit Vertex AI Custom Training Jobs (no Docker required)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--experiment", default=None,
                   choices=list(EXPERIMENTS.keys()),
                   help="Experiment to submit")
    p.add_argument("--sync-code",  action="store_true",
                   help="Sync local code to GCS before submitting")
    p.add_argument("--dry-run",    action="store_true",
                   help="Print what would happen without actually doing it")
    p.add_argument("--list",       action="store_true",
                   help="List all running/recent jobs")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())