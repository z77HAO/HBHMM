#!/usr/bin/env python3
"""Synthetic multisite Gaussian HMM parameter recovery benchmark (HBHMM vs SharedHMM).

Simulates S = 6 sites (20 participants/site, T = 200, D = 10, K = 5) under the four
heterogeneity regimes for (tau_A, tau_mu):
  - None       : (0.0, 0.0)
  - Transition : (0.4, 0.0)
  - Emission   : (0.0, 0.5)
  - Joint      : (0.4, 0.5)
Aligns inferred states to ground truth via the Hungarian algorithm and reports
site-level transition and emission-mean RMSE and 95% credible-interval coverage.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hbhmm import HBHMMV22Config, derived_draws_v22, fit_hbhmm_v22


REGIMES = {
    "None": (0.0, 0.0),
    "Transition": (0.4, 0.0),
    "Emission": (0.0, 0.5),
    "Joint": (0.4, 0.5),
}


def softmax_zero_ref(eta: np.ndarray) -> np.ndarray:
    full = np.concatenate([eta, np.zeros((*eta.shape[:-1], 1))], axis=-1)
    full = full - full.max(axis=-1, keepdims=True)
    e = np.exp(full)
    return e / e.sum(axis=-1, keepdims=True)


def generate_cohort(tau_a: float, tau_mu: float, seed: int, s_sites: int = 6, n_per_site: int = 20,
                    t_len: int = 200, d_dim: int = 10, k_states: int = 5):
    rng = np.random.default_rng(seed)
    pi0 = np.full(k_states, 1.0 / k_states)
    a0 = np.full((k_states, k_states), 0.06 / (k_states - 1))
    np.fill_diagonal(a0, 0.94)
    eta_a0 = np.log(a0[:, :-1] / a0[:, -1:])

    mu0 = rng.normal(0.0, 1.5, size=(k_states, d_dim))
    sigma = rng.uniform(0.6, 0.9, size=(k_states, d_dim))

    u_a = rng.normal(0.0, 1.0, size=(s_sites, k_states, k_states - 1))
    u_mu = rng.normal(0.0, 1.0, size=(s_sites, k_states, d_dim))

    a_site = softmax_zero_ref(eta_a0[None, :, :] + tau_a * u_a)
    mu_site = mu0[None, :, :] + tau_mu * (sigma[None, :, :] * u_mu)

    seqs, site_idx = [], []
    for s in range(s_sites):
        for _ in range(n_per_site):
            z = np.empty(t_len, dtype=int)
            z[0] = rng.choice(k_states, p=pi0)
            for t in range(1, t_len):
                z[t] = rng.choice(k_states, p=a_site[s, z[t - 1]])
            y = rng.normal(mu_site[s, z], sigma[z]).astype(np.float32)
            seqs.append(y)
            site_idx.append(s)

    truth = {"mu0": mu0, "A_site": a_site, "mu_site": mu_site}
    return seqs, site_idx, truth


def evaluate_fit(draws: list[dict], truth: dict) -> dict:
    mu0_hat = torch.stack([d["mu0"] for d in draws], dim=0).mean(dim=0).numpy()
    cost = np.sum((truth["mu0"][:, None, :] - mu0_hat[None, :, :]) ** 2, axis=-1)
    _, perm = linear_sum_assignment(cost)

    a_draws = torch.stack([d["A_site"] for d in draws], dim=0).numpy()[:, :, perm, :][:, :, :, perm]
    mu_draws = torch.stack([d["mu_site"] for d in draws], dim=0).numpy()[:, :, perm, :]

    a_mean = a_draws.mean(axis=0)
    mu_mean = mu_draws.mean(axis=0)

    a_lo, a_hi = np.quantile(a_draws, [0.025, 0.975], axis=0)
    mu_lo, mu_hi = np.quantile(mu_draws, [0.025, 0.975], axis=0)

    tau_mu_med = float(np.median(torch.stack([d["tau_mu"] for d in draws], dim=0).numpy())) if "tau_mu" in draws[0] else 0.0
    return {
        "rmse_A_site": float(np.sqrt(np.mean((a_mean - truth["A_site"]) ** 2))),
        "rmse_mu_site": float(np.sqrt(np.mean((mu_mean - truth["mu_site"]) ** 2))),
        "cp95_A_site": float(np.mean((truth["A_site"] >= a_lo) & (truth["A_site"] <= a_hi)) * 100.0),
        "cp95_mu_site": float(np.mean((truth["mu_site"] >= mu_lo) & (truth["mu_site"] <= mu_hi)) * 100.0),
        "tau_mu_median": tau_mu_med,
    }


def main():
    parser = argparse.ArgumentParser(description="Synthetic multisite Gaussian HMM recovery benchmark.")
    parser.add_argument("--regimes", nargs="+", default=["None", "Transition", "Emission", "Joint"], choices=list(REGIMES))
    parser.add_argument("--replicates", type=int, default=5, help="Number of paired simulation runs per regime")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    sites = [f"Site_{i + 1}" for i in range(6)]
    rows = []
    for reg in args.regimes:
        tau_a, tau_mu = REGIMES[reg]
        for rep in range(args.replicates):
            seqs, site_idx, truth = generate_cohort(tau_a, tau_mu, seed=args.seed + 1000 * rep)
            for model_name, is_hier in [("HBHMM", True), ("SharedHMM", False)]:
                cfg = HBHMMV22Config(K=5, D=10, sites=sites, adapt_A=is_hier, adapt_mu=is_hier, guide_type="normal")
                with tempfile.TemporaryDirectory() as tmpdir:
                    fit_hbhmm_v22(
                        seqs=seqs,
                        site_idx=site_idx,
                        cfg=cfg,
                        outdir=tmpdir,
                        steps=args.steps,
                        restarts=args.restarts,
                        seed=args.seed + rep,
                        device=args.device,
                        n_posterior_draws=args.draws,
                    )
                    _, draws = derived_draws_v22(tmpdir, device="cpu")
                metrics = evaluate_fit(draws, truth)
                rows.append({"regime": reg, "replicate": rep, "model": model_name, **metrics})

    df = pd.DataFrame(rows)
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
    summary = df.groupby(["regime", "model"])[["rmse_A_site", "rmse_mu_site", "cp95_A_site", "cp95_mu_site"]].mean()
    print("\n=== Synthetic Parameter Recovery Summary ===")
    print(summary.to_string(float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
