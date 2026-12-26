#!/usr/bin/env python3
"""Self-contained synthetic multisite rs-fMRI demo of the HBHMM pipeline.

Runs end-to-end in ~15-30 seconds without external clinical datasets:
  1. Simulates 4 acquisition sites (3 source sites + 1 unseen target site) with
     scanner-shifted 90-ROI BOLD sequences and state-specific MDD network shifts.
  2. Applies within-scan ROI standardization and source-only site-balanced PCA (D=20).
  3. Fits HBHMM (guide_type='normal') via Pyro SVI with exact forward marginalization.
  4. Decodes aligned brain-state posteriors Gamma_i on both source and unseen sites
     under the zero-offset shared reference Theta_0 (u = 0) without target refitting.
  5. Computes Kish effective-sample-shrunk 90-ROI covariances, site-balanced
     Riemannian tangent features, and evaluates unseen-site MDD classification.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hbhmm.core import HBHMMV22Config, derived_draws_v22, fit_hbhmm_v22
from hbhmm.fast_decode import decode_global


def spd_power(c: np.ndarray, power: float) -> np.ndarray:
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    floor = max(float(vals[-1]) * 1e-8, 1e-8)
    return (vecs * (np.maximum(vals, floor) ** power)) @ vecs.T


def spd_log(c: np.ndarray) -> np.ndarray:
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    floor = max(float(vals[-1]) * 1e-8, 1e-8)
    return (vecs * np.log(np.maximum(vals, floor))) @ vecs.T


def simulate_multisite_roi_cohort(
    n_sites: int = 4,
    n_per_site: int = 24,
    t_len: int = 160,
    n_rois: int = 90,
    n_states: int = 4,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    base_A = np.full((n_states, n_states), 0.06 / (n_states - 1))
    np.fill_diagonal(base_A, 0.94)

    # Low-rank state spatial factors in 90-ROI space + class perturbation in State 0
    factors = rng.normal(0.0, 0.6, size=(n_states, 6, n_rois))
    mdd_delta = rng.normal(0.0, 0.35, size=(2, n_rois))

    scans, sites, labels = [], [], []
    for s in range(n_sites):
        site_name = f"Site_{s + 1}"
        site_shift = rng.normal(0.0, 0.35, size=(n_states, n_rois))
        for i in range(n_per_site):
            y_cls = int(i >= n_per_site // 2)
            z = np.empty(t_len, dtype=int)
            z[0] = rng.integers(0, n_states)
            for t in range(1, t_len):
                z[t] = rng.choice(n_states, p=base_A[z[t - 1]])
            x = np.empty((t_len, n_rois), dtype=np.float64)
            for t in range(t_len):
                k = z[t]
                latent = rng.normal(size=6) @ factors[k]
                if y_cls == 1 and k == 0:
                    latent += rng.normal(size=2) @ mdd_delta
                x[t] = latent + site_shift[k] + rng.normal(0.0, 0.8, size=n_rois)
            # Within-scan ROI standardization
            x = (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-8)
            scans.append(x)
            sites.append(site_name)
            labels.append(y_cls)
    return scans, np.asarray(sites), np.asarray(labels, dtype=int)


def extract_riemannian_features(
    scans_tr: list[np.ndarray],
    gammas_tr: list[np.ndarray],
    sites_tr: np.ndarray,
    scans_te: list[np.ndarray],
    gammas_te: list[np.ndarray],
    kappa_mult: float = 3.0,
    rho: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    n_rois = scans_tr[0].shape[1]
    n_states = gammas_tr[0].shape[1]
    kappa = kappa_mult * n_rois
    iu = np.triu_indices(n_rois)
    off_diag = iu[0] != iu[1]

    def shrunk_moments(scans: list[np.ndarray], gammas: list[np.ndarray]):
        means_all, covs_all = [], []
        for x, g in zip(scans, gammas):
            t_len = len(x)
            c_full = (x.T @ x) / float(t_len)
            c_full = (1.0 - rho) * c_full + rho * (np.trace(c_full) / n_rois) * np.eye(n_rois)
            m_subj, c_subj = [], []
            for k in range(n_states):
                w = np.clip(g[:, k], 0.0, None)
                sw = float(w.sum())
                sw2 = float(np.dot(w, w))
                neff = (sw * sw / sw2) if sw2 > 1e-12 else 0.0
                beta = kappa / (neff + kappa)
                if sw > 1e-8:
                    mk = (w[:, None] * x).sum(axis=0) / sw
                    xc = x - mk
                    ck = ((xc.T * w) @ xc) / sw
                    ck = (1.0 - rho) * ck + rho * (np.trace(ck) / n_rois) * np.eye(n_rois)
                else:
                    mk = np.zeros(n_rois)
                    ck = c_full.copy()
                m_subj.append((1.0 - beta) * mk)
                c_subj.append((1.0 - beta) * ck + beta * c_full)
            means_all.append(m_subj)
            covs_all.append(c_subj)
        return means_all, covs_all

    m_tr, c_tr = shrunk_moments(scans_tr, gammas_tr)
    m_te, c_te = shrunk_moments(scans_te, gammas_te)

    # Site-balanced reference covariance G_k fitted strictly on source sites
    uniq_sites = sorted(set(sites_tr.tolist()))
    inv_sqrt_G = []
    for k in range(n_states):
        site_means = []
        for s in uniq_sites:
            idxs = [i for i, st in enumerate(sites_tr) if st == s]
            site_means.append(np.mean([c_tr[i][k] for i in idxs], axis=0))
        Gk = np.mean(site_means, axis=0)
        inv_sqrt_G.append(spd_power(Gk, -0.5))

    def project(means_list, covs_list):
        rows = []
        for m_subj, c_subj in zip(means_list, covs_list):
            parts = []
            for k in range(n_states):
                wh = inv_sqrt_G[k] @ c_subj[k] @ inv_sqrt_G[k]
                tang = spd_log(wh)[iu].copy()
                tang[off_diag] *= math.sqrt(2.0)
                parts.append(m_subj[k])
                parts.append(tang)
            rows.append(np.concatenate(parts))
        return np.vstack(rows)

    return project(m_tr, c_tr), project(m_te, c_te)


def main():
    parser = argparse.ArgumentParser(description="HBHMM synthetic multisite quickstart demo.")
    parser.add_argument("--steps", type=int, default=250, help="SVI optimization steps for demo")
    parser.add_argument("--draws", type=int, default=32, help="Posterior draws for shared-reference decoding")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    print("1. Simulating 4-site 90-ROI rs-fMRI cohort (3 source sites, 1 unseen test site)...")
    scans, sites, labels = simulate_multisite_roi_cohort()
    held_out = "Site_4"
    tr_mask = sites != held_out
    te_mask = sites == held_out

    scans_tr = [scans[i] for i in np.flatnonzero(tr_mask)]
    scans_te = [scans[i] for i in np.flatnonzero(te_mask)]
    sites_tr = sites[tr_mask]
    y_tr, y_te = labels[tr_mask], labels[te_mask]

    # Source-only site-balanced PCA (D = 20)
    uniq_src = sorted(set(sites_tr.tolist()))
    pca_blocks = [np.vstack([scans_tr[i] for i, s in enumerate(sites_tr) if s == st]) for st in uniq_src]
    min_tp = min(len(b) for b in pca_blocks)
    pca = PCA(n_components=20, random_state=42).fit(np.vstack([b[:min_tp] for b in pca_blocks]))
    seqs_tr = [pca.transform(x).astype(np.float32) for x in scans_tr]
    seqs_te = [pca.transform(x).astype(np.float32) for x in scans_te]
    site_to_idx = {s: idx for idx, s in enumerate(uniq_src)}
    site_idx_tr = [site_to_idx[s] for s in sites_tr]

    cfg = HBHMMV22Config(K=4, D=20, sites=uniq_src, guide_type="normal")
    with tempfile.TemporaryDirectory() as tmpdir:
        print("2. Fitting HBHMM via variational inference with exact forward marginalization...")
        fit_hbhmm_v22(
            seqs=seqs_tr,
            site_idx=site_idx_tr,
            cfg=cfg,
            outdir=tmpdir,
            steps=args.steps,
            batch_size=16,
            lr=0.008,
            restarts=1,
            device=args.device,
            n_posterior_draws=args.draws,
        )
        _, draws = derived_draws_v22(tmpdir, device="cpu")

    print("3. Running zero-offset shared-reference decoding (Theta_0, u = 0) on source & unseen sites...")
    gammas_tr = decode_global(seqs_tr, draws)
    gammas_te = decode_global(seqs_te, draws)

    print("4. Constructing state-conditioned 90-ROI Riemannian tangent features & global-RMS linear readout...")
    X_tr, X_te = extract_riemannian_features(scans_tr, gammas_tr, sites_tr, scans_te, gammas_te)
    mu_tr = X_tr.mean(axis=0, keepdims=True)
    rms = max(float(np.sqrt(np.mean((X_tr - mu_tr) ** 2))), 1e-8)
    X_tr_s = (X_tr - mu_tr) / rms
    X_te_s = (X_te - mu_tr) / rms

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr_s, y_tr)
    scores = clf.decision_function(X_te_s)
    preds = (scores >= 0.0).astype(int)

    auc = roc_auc_score(y_te, scores)
    bacc = balanced_accuracy_score(y_te, preds)
    print(f"[Quickstart Complete] Unseen {held_out} ROC-AUC = {auc:.4f}, Balanced Accuracy = {bacc:.4f}")


if __name__ == "__main__":
    main()
