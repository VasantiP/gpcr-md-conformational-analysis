"""residual_analysis.py

Measures how much predictive value the transformer adds beyond family identity,
using protein-level GroupKFold to prevent chunk-level leakage.

Usage:
    python residual_analysis.py \
        --preds transformer_seed3_preds.csv \
        --full-csv gpcrmd_v2_with_family_split.csv
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--preds',    required=True)
    p.add_argument('--full-csv', required=True)
    p.add_argument('--n-splits', type=int, default=5)
    return p.parse_args()


def bootstrap_auroc(y, prob, n_boot=2000, seed=42):
    """Bootstrap 95% CI for AUROC."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(roc_auc_score(y[idx], prob[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main(args):
    preds = pd.read_csv(args.preds)
    df    = pd.read_csv(args.full_csv)
    train = df[df['split'] == 'protein_holdout_train']

    print(f"Test chunks:  {len(preds)}")
    print(f"Proteins:     {preds['traj_id'].nunique()}")
    print(f"pos_frac:     {preds['y'].mean():.3f}")

    y      = preds['y'].values
    groups = preds['traj_id'].values   # keep protein chunks together in CV

    enc    = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_fam  = enc.fit_transform(preds[['family']])
    X_comb = np.hstack([X_fam, preds[['prob']].values])

    n_splits = min(args.n_splits, preds['traj_id'].nunique())
    gkf      = GroupKFold(n_splits=n_splits)

    prob_fam  = np.zeros(len(y))
    prob_comb = np.zeros(len(y))

    for tr, te in gkf.split(X_fam, y, groups):
        lr1 = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        lr1.fit(X_fam[tr], y[tr])
        prob_fam[te] = lr1.predict_proba(X_fam[te])[:, 1]

        lr2 = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        lr2.fit(X_comb[tr], y[tr])
        prob_comb[te] = lr2.predict_proba(X_comb[te])[:, 1]

    # Family prevalence from training set (zero leakage)
    fam_rate  = train.groupby('family')['y'].mean()
    prob_prev = preds['family'].map(fam_rate).fillna(train['y'].mean()).values

    auroc_prev        = roc_auc_score(y, prob_prev)
    auroc_fam_gcv     = roc_auc_score(y, prob_fam)
    auroc_transformer = roc_auc_score(y, preds['prob'].values)
    auroc_comb_gcv    = roc_auc_score(y, prob_comb)

    print(f"\n{'Model':<48} {'AUROC':>8}  Note")
    print("─" * 72)
    print(f"{'Chance':<48} {'0.500':>8}")
    print(f"{'Family prevalence rate (no fitting)':<48} {auroc_prev:>8.4f}  no leakage")
    print(f"{'Family LR (protein GroupKFold)':<48} {auroc_fam_gcv:>8.4f}  correct CV")
    print(f"{'Transformer only':<48} {auroc_transformer:>8.4f}  no leakage")
    print(f"{'Family + transformer (protein GroupKFold)':<48} {auroc_comb_gcv:>8.4f}  correct CV")
    print()
    print(f"Incremental lift family → family+transformer: "
          f"{auroc_comb_gcv - auroc_fam_gcv:+.4f}")
    print(f"Transformer vs family prevalence:             "
          f"{auroc_transformer - auroc_prev:+.4f}")
    print()
    print("Interpretation:")
    print("  Incremental lift = trajectory-specific signal beyond family identity")
    print("  (lower bound — meta-model may not capture nonlinear interactions)")

    # Within-family with bootstrap CIs
    print(f"\n=== Within-family transformer AUROC ===")
    print(f"{'Family':<25} {'n':>5}  {'pos%':>6}  {'AUROC':>7}  {'95% CI':>16}")
    print("─" * 68)
    for fam in sorted(preds['family'].unique()):
        sub = preds[preds['family'] == fam]
        if sub['y'].nunique() < 2 or len(sub) < 10:
            print(f"  {fam:<23} (skipped: n={len(sub)}, "
                  f"classes={sub['y'].nunique()})")
            continue
        y_f    = sub['y'].values
        prob_f = sub['prob'].values
        auroc  = roc_auc_score(y_f, prob_f)
        lo, hi = bootstrap_auroc(y_f, prob_f)
        print(f"  {fam:<23} {len(sub):>5}  {sub['y'].mean():>6.1%}  "
              f"{auroc:>7.4f}  [{lo:.3f}, {hi:.3f}]")


if __name__ == '__main__':
    main(parse_args())