"""State-conditioned ROI Riemannian tangent-space representation and linear readout."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression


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


def sym_upper_vec(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    iu = np.triu_indices(n)
    v = mat[iu].copy()
    v[iu[0] != iu[1]] *= math.sqrt(2.0)
    return v


def isotropic_shrink(cov: np.ndarray, rho: float = 0.1) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    n = cov.shape[0]
    return (1.0 - rho) * cov + rho * (float(np.trace(cov)) / float(n)) * np.eye(n)


def compute_shrunk_state_moments(
    z_scan: np.ndarray,
    gamma: np.ndarray,
    kappa: float,
    rho: float = 0.1,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute Kish effective-sample-shrunk state means and SPD covariances (Eq. 7)."""
    x = np.asarray(z_scan, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    t_len, n_rois = x.shape
    n_states = g.shape[1]

    c_full = isotropic_shrink((x.T @ x) / float(t_len), rho=rho)
    means, covs = [], []
    for k in range(n_states):
        w = np.clip(g[:, k], 0.0, None)
        sw = float(w.sum())
        sw2 = float(np.dot(w, w))
        n_eff = (sw * sw / sw2) if sw2 > 1e-12 else 0.0
        beta = float(kappa) / (n_eff + float(kappa))
        if sw > 1e-8:
            mk = (w[:, None] * x).sum(axis=0) / sw
            xc = x - mk
            ck = isotropic_shrink(((xc.T * w) @ xc) / sw, rho=rho)
        else:
            mk = np.zeros(n_rois, dtype=np.float64)
            ck = c_full.copy()
        means.append((1.0 - beta) * mk)
        covs.append((1.0 - beta) * ck + beta * c_full)
    return means, covs


@dataclass
class RiemannianStateEncoder:
    """Site-balanced Riemannian tangent projection for state-conditioned ROI covariances."""

    kappa_mult: float = 3.0
    rho: float = 0.1
    inv_sqrt_refs_: Optional[list[np.ndarray]] = None
    state_weights_: Optional[np.ndarray] = None

    def fit_transform(
        self,
        z_scans: Sequence[np.ndarray],
        gammas: Sequence[np.ndarray],
        sites: Sequence[str],
        state_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n_rois = z_scans[0].shape[1]
        n_states = gammas[0].shape[1]
        kappa = self.kappa_mult * float(n_rois)

        all_means, all_covs = [], []
        for x, g in zip(z_scans, gammas):
            m_i, c_i = compute_shrunk_state_moments(x, g, kappa=kappa, rho=self.rho)
            all_means.append(m_i)
            all_covs.append(c_i)

        uniq_sites = sorted(set(sites))
        self.inv_sqrt_refs_ = []
        for k in range(n_states):
            per_site = [
                np.mean([all_covs[i][k] for i, s in enumerate(sites) if s == st], axis=0)
                for st in uniq_sites
            ]
            g_k = np.mean(per_site, axis=0)
            self.inv_sqrt_refs_.append(spd_power(g_k, -0.5))

        if state_weights is None:
            self.state_weights_ = np.ones(n_states, dtype=np.float64)
        else:
            w = np.asarray(state_weights, dtype=np.float64)
            self.state_weights_ = w / max(float(w.mean()), 1e-8)

        return self._project(all_means, all_covs)

    def transform(
        self,
        z_scans: Sequence[np.ndarray],
        gammas: Sequence[np.ndarray],
    ) -> np.ndarray:
        if self.inv_sqrt_refs_ is None or self.state_weights_ is None:
            raise RuntimeError("RiemannianStateEncoder must be fitted on source sites first.")
        n_rois = z_scans[0].shape[1]
        kappa = self.kappa_mult * float(n_rois)
        all_means, all_covs = [], []
        for x, g in zip(z_scans, gammas):
            m_i, c_i = compute_shrunk_state_moments(x, g, kappa=kappa, rho=self.rho)
            all_means.append(m_i)
            all_covs.append(c_i)
        return self._project(all_means, all_covs)

    def _project(
        self,
        all_means: list[list[np.ndarray]],
        all_covs: list[list[np.ndarray]],
    ) -> np.ndarray:
        assert self.inv_sqrt_refs_ is not None and self.state_weights_ is not None
        rows = []
        for m_i, c_i in zip(all_means, all_covs):
            blocks = []
            for k, inv_g in enumerate(self.inv_sqrt_refs_):
                wk = math.sqrt(float(self.state_weights_[k]))
                whitened = inv_g @ c_i[k] @ inv_g
                tangent = sym_upper_vec(spd_log(whitened))
                blocks.append(wk * m_i[k])
                blocks.append(wk * tangent)
            rows.append(np.concatenate(blocks))
        return np.vstack(rows)


def extract_whole_scan_riemannian(
    z_scans_tr: Sequence[np.ndarray],
    sites_tr: Sequence[str],
    z_scans_te: Sequence[np.ndarray],
    rho: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Static whole-scan 90-ROI Riemannian tangent baseline (GlobalROI ablation arm)."""
    covs_tr = [isotropic_shrink((x.T @ x) / float(len(x)), rho=rho) for x in z_scans_tr]
    covs_te = [isotropic_shrink((x.T @ x) / float(len(x)), rho=rho) for x in z_scans_te]
    uniq_sites = sorted(set(sites_tr))
    g_ref = np.mean(
        [np.mean([covs_tr[i] for i, s in enumerate(sites_tr) if s == st], axis=0) for st in uniq_sites],
        axis=0,
    )
    inv_g = spd_power(g_ref, -0.5)
    x_tr = np.vstack([sym_upper_vec(spd_log(inv_g @ c @ inv_g)) for c in covs_tr])
    x_te = np.vstack([sym_upper_vec(spd_log(inv_g @ c @ inv_g)) for c in covs_te])
    return x_tr, x_te


def fit_rms_linear_classifier(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    c_reg: float = 1.0,
    sites_tr: Optional[Sequence[str]] = None,
    propensity_balance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Source-fitted global-RMS scaling + L2-regularized logistic classifier."""
    mu = x_tr.mean(axis=0, keepdims=True)
    rms = max(float(np.sqrt(np.mean((x_tr - mu) ** 2))), 1e-8)
    x_tr_s = (x_tr - mu) / rms
    x_te_s = (x_te - mu) / rms

    sample_weight = None
    if propensity_balance and sites_tr is not None:
        sample_weight = np.ones(len(y_tr), dtype=np.float64)
        s_arr = np.asarray(sites_tr)
        for st in sorted(set(sites_tr)):
            for cls in (0, 1):
                mask = (s_arr == st) & (y_tr == cls)
                cnt = int(mask.sum())
                if cnt > 0:
                    sample_weight[mask] = 1.0 / float(cnt)
        sample_weight *= len(y_tr) / sample_weight.sum()

    clf = LogisticRegression(
        C=c_reg,
        class_weight=None if sample_weight is not None else "balanced",
        max_iter=1000,
        random_state=42,
    )
    clf.fit(x_tr_s, y_tr, sample_weight=sample_weight)
    scores = clf.decision_function(x_te_s)
    preds = (scores >= 0.0).astype(int)
    return scores, preds
