#!/usr/bin/env python3
"""Leave-one-site-out (LOSO) cross-site MDD classification and controlled ablation.

Supports:
  - Full-source LOSO (`--per-site-budget 0`) and class-balanced limited-source
    budgets (`--per-site-budget 2 4 6 8 16 32`) on REST-meta-MDD or SRPBS.
  - Three modeling modes under the unified 90-ROI Riemannian pipeline:
      * `hbhmm`      : Hierarchical Bayesian HMM + zero-offset shared-reference decoding
      * `shared_hmm` : Complete-pooling HMM (tau_A = tau_mu = 0)
      * `global_roi` : Static whole-scan 90-ROI Riemannian tangent covariance
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hbhmm import (
    HBHMMV22Config,
    RiemannianStateEncoder,
    SourceOnlyPCATransform,
    decode_global,
    derived_draws_v22,
    discover_dataset,
    extract_whole_scan_riemannian,
    fit_hbhmm_v22,
    fit_rms_linear_classifier,
    load_timeseries,
    participant_zscore,
    validate_loso_dataset,
)


def subsample_source_records(records, per_site_budget: int, seed: int):
    if per_site_budget <= 0:
        return list(records)
    if per_site_budget % 2 != 0:
        raise ValueError("--per-site-budget must be an even integer (equal HC and MDD per site).")
    n_half = per_site_budget // 2
    rng = np.random.default_rng(seed)
    chosen = []
    sites = sorted({r.site for r in records})
    for st in sites:
        for lbl in (0, 1):
            pool = [r for r in records if r.site == st and r.label == lbl]
            if len(pool) < n_half:
                raise ValueError(f"Site {st} label={lbl} has {len(pool)} scans < {n_half}.")
            idxs = rng.choice(len(pool), size=n_half, replace=False)
            chosen.extend(pool[int(i)] for i in sorted(idxs))
    return chosen


def main():
    parser = argparse.ArgumentParser(description="HBHMM cross-site LOSO MDD classification.")
    parser.add_argument("--dataset", required=True, choices=["rest", "srpbs"])
    parser.add_argument("--data-root", required=True, type=Path, help="Path to cohort folder")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--mode", default="hbhmm", choices=["hbhmm", "shared_hmm", "global_roi"])
    parser.add_argument("--states", type=int, default=7, help="Number of latent states K")
    parser.add_argument("--pca-dim", type=int, default=20, help="Site-balanced PCA dimension D")
    parser.add_argument("--per-site-budget", type=int, default=0, help="0 for full source, or even n (e.g. 2..32)")
    parser.add_argument("--steps", type=int, default=3000, help="Variational optimization steps")
    parser.add_argument("--restarts", type=int, default=3, help="Number of random restarts")
    parser.add_argument("--draws", type=int, default=128, help="Posterior draws for decoding")
    parser.add_argument("--tau-weighting", action="store_true", help="Apply unsupervised tau_mu state weighting")
    parser.add_argument("--propensity-balance", action="store_true", help="Within-site class propensity balancing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    records = discover_dataset(args.data_root, dataset=args.dataset, n_rois=90)
    validate_loso_dataset(records)
    sites = sorted({r.site for r in records})
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    for fold_idx, test_site in enumerate(sites):
        tr_pool = [r for r in records if r.site != test_site]
        te_recs = [r for r in records if r.site == test_site]
        tr_recs = subsample_source_records(tr_pool, args.per_site_budget, seed=args.seed + 100 * fold_idx)

        z_tr = [participant_zscore(load_timeseries(r)) for r in tr_recs]
        z_te = [participant_zscore(load_timeseries(r)) for r in te_recs]
        sites_tr = [r.site for r in tr_recs]
        y_tr = np.asarray([r.label for r in tr_recs], dtype=int)
        y_te = np.asarray([r.label for r in te_recs], dtype=int)

        if args.mode == "global_roi":
            x_tr, x_te = extract_whole_scan_riemannian(z_tr, sites_tr, z_te)
        else:
            tx = SourceOnlyPCATransform(
                n_components=args.pca_dim,
                seed=args.seed,
                subject_normalization="zscore",
            ).fit(tr_recs)
            seqs_tr = [tx.transform_array(load_timeseries(r)).astype(np.float32) for r in tr_recs]
            seqs_te = [tx.transform_array(load_timeseries(r)).astype(np.float32) for r in te_recs]

            src_sites = sorted(set(sites_tr))
            s_map = {s: i for i, s in enumerate(src_sites)}
            s_idx = [s_map[s] for s in sites_tr]

            is_hier = args.mode == "hbhmm"
            cfg = HBHMMV22Config(
                K=args.states,
                D=args.pca_dim,
                sites=src_sites,
                adapt_A=is_hier,
                adapt_mu=is_hier,
                guide_type="normal",
            )
            fit_dir = args.out_dir / f"fold_{test_site}"
            fit_hbhmm_v22(
                seqs=seqs_tr,
                site_idx=s_idx,
                cfg=cfg,
                outdir=fit_dir,
                steps=args.steps,
                restarts=args.restarts,
                seed=args.seed + fold_idx,
                device=args.device,
                n_posterior_draws=args.draws,
            )
            _, draws = derived_draws_v22(fit_dir, device="cpu")
            gammas_tr = decode_global(seqs_tr, draws)
            gammas_te = decode_global(seqs_te, draws)

            state_w = None
            if args.tau_weighting and is_hier and "tau_mu" in draws[0]:
                tau_med = torch.median(torch.stack([d["tau_mu"] for d in draws], dim=0), dim=0).values.numpy()
                state_w = 1.0 / (1.0 + (tau_med / 0.25) ** 2)

            enc = RiemannianStateEncoder(kappa_mult=3.0, rho=0.1)
            x_tr = enc.fit_transform(z_tr, gammas_tr, sites_tr, state_weights=state_w)
            x_te = enc.transform(z_te, gammas_te)

        scores, preds = fit_rms_linear_classifier(
            x_tr,
            y_tr,
            x_te,
            sites_tr=sites_tr,
            propensity_balance=args.propensity_balance,
        )
        row = {
            "site": test_site,
            "n_test": len(y_te),
            "roc_auc": float(roc_auc_score(y_te, scores)),
            "balanced_acc": float(balanced_accuracy_score(y_te, preds)),
            "accuracy": float(accuracy_score(y_te, preds)),
            "f1": float(f1_score(y_te, preds, zero_division=0)),
        }
        fold_rows.append(row)
        print(f"[{test_site}] ROC-AUC={row['roc_auc']:.4f}  Bal.Acc={row['balanced_acc']:.4f}")

    df = pd.DataFrame(fold_rows)
    df.to_csv(args.out_dir / "site_metrics.csv", index=False)
    macro = df[["roc_auc", "balanced_acc", "accuracy", "f1"]].mean()
    print("\n=== Unweighted Site-Macro Summary ===")
    print(macro.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
