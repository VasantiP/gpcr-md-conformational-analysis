# Decomposing Predictive Signal in GPCR Molecular Dynamics Reveals the Dominant Role of Family Structure

**MLSB Workshop, NeurIPS 2026**

Ellie Lin · Ion Martinis · Vasanti Wall-Persad — Stanford University

This repository contains code to reproduce all experiments in the paper.

---

## Quickstart: reproduce paper results

```bash
git clone https://github.com/VasantiP/gpcr-md-conformational-analysis
cd gpcr-md-conformational-analysis
conda env create -f environment.yml
conda activate md_prediction_gpu
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install lightning wandb mambapy
```

All experiments read from Google Cloud Storage. Set up credentials once:

```bash
gcloud auth application-default login
```

### Table 1: Architecture comparison (5 seeds)

```bash
# Transformer — seeds 1, 2, 3, 5, 42
for seed in 1 2 3 5 42; do
    python train.py --config configs/transformer.yaml --seed $seed \
        --run-name transformer_seed${seed}
done

# Mamba — seeds 1, 2, 3, 5, 42
for seed in 1 2 3 5 42; do
    python train.py --config configs/mamba_v2.yaml --seed $seed \
        --run-name mamba_seed${seed}
done

# Shuffled frames (frame permutation ablation) — seeds 1, 2, 3, 5, 42
for seed in 1 2 3 5 42; do
    python train.py --config configs/transformer_shuffle_frames.yaml --seed $seed \
        --run-name shuffle_seed${seed}
done
```

Or submit all jobs in parallel on Vertex AI (requires GCP project):

```bash
python jobs/submit_jobs.py --sync-code
python jobs/submit_jobs.py --experiment seed_sweep_extended
python jobs/submit_jobs.py --experiment mamba_seed_sweep_extended
python jobs/submit_jobs.py --experiment permute_frames_extended
```

### Table 2: Split robustness (3 protein assignments × 3 seeds)

```bash
# Original split already covered above (seeds 2, 3, 42)
# Alternate splits:
python jobs/submit_jobs.py --experiment split_robustness
```

### Figure 2: Family prevalence

```bash
python probes/family_prevalence.py \
    --csv data/metadata/gpcrmd_v2.csv \
    --out results/fig2_family_prevalence.png
```

### Figure 4: Within-family AUROC across seeds

```bash
# First save per-chunk predictions for each seed
for seed in 1 2 3 5 42; do
    python evaluate.py \
        --checkpoint gs://cs229-central/checkpoints/transformer_seed${seed}/best*.ckpt \
        --config configs/transformer.yaml \
        --save-preds results/transformer_seed${seed}_preds.csv
done

# Then run residual analysis
python probes/residual_analysis.py \
    --preds "results/transformer_seed*_preds.csv" \
    --full-csv data/metadata/gpcrmd_v2.csv
```

### Family prevalence baseline (AUROC 0.734)

```bash
python probes/family_prevalence.py --csv data/metadata/gpcrmd_v2.csv
```

### Embedding variance diagnostic (Section 4.6)

```bash
python diagnose_embedding_variance.py \
    --csv data/metadata/gpcrmd_v2.csv \
    --root-dir gs://cs229-central/data/raw_esmif_chunks
```

---

## Repository structure

```
├── train.py                        # Single entry point for all models
├── evaluate.py                     # Evaluate checkpoint, optionally save predictions
├── diagnose_embedding_variance.py  # ESM-IF within/between variance analysis
├── configs/
│   ├── transformer.yaml            # ALiBi Transformer (primary model)
│   ├── mamba_v2.yaml               # Mamba (fair comparison)
│   └── transformer_shuffle_frames.yaml  # Frame permutation ablation
├── probes/
│   ├── residual_analysis.py        # Within-family AUROC + bootstrap CIs
│   └── family_prevalence.py        # Family prevalence baseline
├── jobs/
│   └── submit_jobs.py              # Vertex AI Custom Job submission
├── src/
│   ├── data/                       # Dataset, datamodule, loaders, GCS cache
│   ├── models/                     # Transformer, Mamba, registry
│   └── training/                   # LightningModule, losses, metrics
├── data/
│   └── metadata/
│       └── gpcrmd_v2.csv           # Master split CSV (committed)
└── tests/                          # Smoke tests (pytest)
```

---

## Setup

### CPU (local)

```bash
conda env create -f environment.yml
conda activate md_prediction_cpu
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu
pip install lightning wandb mambapy
```

### GPU (Vertex AI)

```bash
conda env create -f environment-gpu.yml
conda activate md_prediction_gpu
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118
pip install lightning wandb
pip install mamba-ssm causal-conv1d --no-build-isolation
```

### Verify

```bash
pytest tests/ -v
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Data

ESM-IF chunk files are stored in GCS at `gs://cs229-central/data/raw_esmif_chunks/`.
The master split CSV at `data/metadata/gpcrmd_v2.csv` is committed to the repo.

Raw trajectories are from [GPCRmd](https://www.gpcrmd.org/)
(Rodríguez-Espigares et al., Nature Methods 2020).
ESM-IF embeddings were generated using
[ESM-IF1](https://github.com/facebookresearch/esm) on per-frame backbone
structures extracted with MDAnalysis.

Access to the GCS bucket requires credentials. Contact
<> to request read access, or regenerate
embeddings from raw trajectories using the pipeline in `scripts/`.

---

## Key configs

| Config | Description |
|--------|-------------|
| `transformer.yaml` | ALiBi Transformer, protein holdout split |
| `mamba_v2.yaml` | Mamba comparison (matched capacity) |
| `transformer_shuffle_frames.yaml` | Frame permutation ablation |
| `transformer_family_holdout.yaml` | Family holdout evaluation |

Override any config value from CLI:

```bash
python train.py --config configs/transformer.yaml --seed 42 --split protein_holdout_s7
```

---

## Architecture notes

**Single training loop.** All models share `train.py` and one `LightningModule`.
Switching architectures is a config change.

**One master CSV.** A single CSV with a `split` column supports all evaluation
settings. Switch evaluation with `--split family_holdout` — no new files needed.

**Swappable loaders.** `src/data/loaders.py` registers `(load_fn, collate_fn)` pairs
per embedding type. Adding a new embedding (e.g. ESM-3) requires only two functions
and one registry entry.

**Output type.** Transformer/Mamba output logits; set `output_type: logits` in config.
Do not add sigmoid to these outputs — the loss function handles it.