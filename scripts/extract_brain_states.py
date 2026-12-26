#!/usr/bin/env python3
"""Unsupervised full-cohort HBHMM fit and multi-scanner brain-state characterization.

Exports:
  - `shared_transition_A0.csv`      : Posterior-mean zero-offset shared transition matrix A_0
  - `state_summary_metrics.csv`     : Equal-site fractional occupancy, mean dwell time, visitation,
                                      and cross-site heterogeneity scales (tau_A, tau_mu, RMS shift)
  - `state_<k>_roi_correlation.csv` : Posterior-weighted 90 x 90 ROI functional connectivity matrices
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hbhmm import (
    HBHMMV22Config,
    SourceOnlyPCATransform,
    decode_global,
    derived_draws_v22,
    discover_dataset,
    fit_hbhmm_v22,
    load_timeseries,
    participant_zscore,
)


def weighted_corr(z_list: list[np.ndarray], g_list: list[np.ndarray], state_k: int) -> np.ndarray:
    n_rois = z_list[0].shape[1]
    sw = 0.0
    s_x = np.zeros(n_rois, dtype=np.float64)
    for x, g in zip(z_list, g_list):
        w = np.clip(g[:, state_k], 0.0, None)
        sw += float(w.sum())
        s_x += (w[:, None] * x).sum(axis=0)
    mu = s_x / max(sw, 1e-12)
    cov = np.zeros((n_rois, n_rois), dtype=np.float64)
    for x, g in zip(z_list, g_list):
        w = np.clip(g[:, state_k], 0.0, None)
        xc = x - mu
        cov += (xc.T * w) @ xc
    cov /= max(sw, 1e-12)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def mean_dwell_from_path(path: np.ndarray, k: int) -> float:
    pos = np.flatnonzero(path == k)
    if len(pos) == 0:
        return 0.0
    breaks = np.r_[True, np.diff(pos) > 1]
    starts = np.flatnonzero(breaks)
    lengths = np.diff(np.r_[starts, len(pos)])
    return float(np.mean(lengths))


def main():
    parser = argparse.ArgumentParser(description="Unsupervised full-cohort HBHMM brain-state analysis.")
    parser.add_argument("--dataset", required=True, choices=["rest", "srpbs"])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--states", type=int, default=7)
    parser.add_argument("--pca-dim", type=int, default=20)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    records = discover_dataset(args.data_root, dataset=args.dataset, n_rois=90)
    sites = sorted({r.site for r in records})
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tx = SourceOnlyPCATransform(
        n_components=args.pca_dim,
        seed=args.seed,
        subject_normalization="zscore",
    ).fit(records)
    z_scans = [participant_zscore(load_timeseries(r)) for r in records]
    seqs = [tx.transform_array(load_timeseries(r)).astype(np.float32) for r in records]
    s_map = {s: i for i, s in enumerate(sites)}
    s_idx = [s_map[r.site] for r in records]

    cfg = HBHMMV22Config(K=args.states, D=args.pca_dim, sites=sites, guide_type="normal")
    fit_dir = args.out_dir / "full_cohort_fit"
    fit_hbhmm_v22(
        seqs=seqs,
        site_idx=s_idx,
        cfg=cfg,
        outdir=fit_dir,
        steps=args.steps,
        restarts=args.restarts,
        seed=args.seed,
        device=args.device,
        n_posterior_draws=args.draws,
    )

    _, draws = derived_draws_v22(fit_dir, device="cpu")
    gammas = decode_global(seqs, draws)

    a0_mean = torch.stack([d["A0"] for d in draws], dim=0).mean(dim=0).numpy()
    pd.DataFrame(a0_mean).to_csv(args.out_dir / "shared_transition_A0.csv", index=False)

    tau_a_med = torch.median(torch.stack([d["tau_A"] for d in draws], dim=0), dim=0).values.numpy()
    tau_mu_med = torch.median(torch.stack([d["tau_mu"] for d in draws], dim=0), dim=0).values.numpy()
    a_site_mean = torch.stack([d["A_site"] for d in draws], dim=0).mean(dim=0).numpy()  # S x K x K
    mu_site_mean = torch.stack([d["mu_site"] for d in draws], dim=0).mean(dim=0).numpy()  # S x K x D
    mu0_mean = torch.stack([d["mu0"] for d in draws], dim=0).mean(dim=0).numpy()
    sigma_mean = torch.stack([d["sigma"] for d in draws], dim=0).mean(dim=0).numpy()

    rows = []
    for k in range(args.states):
        corr_k = weighted_corr(z_scans, gammas, k)
        pd.DataFrame(corr_k).to_csv(args.out_dir / f"state_{k + 1:02d}_roi_correlation.csv", index=False)

        per_site_fo = []
        dwells, visited = [], 0
        for st in sites:
            st_gammas = [gammas[i] for i, r in enumerate(records) if r.site == st]
            per_site_fo.append(float(np.mean([g[:, k].mean() for g in st_gammas])))
        for g in gammas:
            path = np.argmax(g, axis=1)
            if np.any(path == k):
                visited += 1
                dwells.append(mean_dwell_from_path(path, k))

        self_diag = a_site_mean[:, k, k]
        std_shift = (mu_site_mean[:, k, :] - mu0_mean[None, k, :]) / np.maximum(sigma_mean[None, k, :], 1e-8)
        rms_shift = float(np.sqrt(np.mean(std_shift ** 2)))
        off_mask = ~np.eye(90, dtype=bool)

        rows.append({
            "state": k + 1,
            "self_transition_A0": float(a0_mean[k, k]),
            "equal_site_FO": float(np.mean(per_site_fo)),
            "mean_dwell_TR": float(np.mean(dwells)) if dwells else 0.0,
            "visitation_ratio": float(visited) / float(len(gammas)),
            "mean_offdiag_abs_r": float(np.mean(np.abs(corr_k[off_mask]))),
            "tau_A_median": float(tau_a_med[k]),
            "tau_mu_median": float(tau_mu_med[k]),
            "cross_site_self_trans_range": float(self_diag.max() - self_diag.min()),
            "cross_site_emission_rms": rms_shift,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(args.out_dir / "state_summary_metrics.csv", index=False)
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
