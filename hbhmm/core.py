from __future__ import annotations
import math
import torch
import numpy as np

LOG2PI = math.log(2.0 * math.pi)

def append_zero_logits(x: torch.Tensor) -> torch.Tensor:
    z = torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
    return torch.cat([x, z], dim=-1)

def logits_to_probs(x_reduced: torch.Tensor) -> torch.Tensor:
    return torch.softmax(append_zero_logits(x_reduced), dim=-1)

def gaussian_log_prob_diag(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    # y: T x D ; mu/sigma: K x D -> T x K
    y2 = y[:, None, :]
    z = (y2 - mu[None, :, :]) / sigma[None, :, :]
    return -0.5 * (z * z + 2.0 * torch.log(sigma[None, :, :]) + LOG2PI).sum(dim=-1)

def hmm_loglik(y: torch.Tensor, pi: torch.Tensor, A: torch.Tensor,
               mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    emit = gaussian_log_prob_diag(y, mu, sigma)
    logpi = torch.log(pi.clamp_min(1e-12))
    logA = torch.log(A.clamp_min(1e-12))
    alpha = logpi + emit[0]
    for t in range(1, y.shape[0]):
        alpha = emit[t] + torch.logsumexp(alpha[:, None] + logA, dim=0)
    return torch.logsumexp(alpha, dim=0)

@torch.no_grad()
def forward_backward(y: torch.Tensor, pi: torch.Tensor, A: torch.Tensor,
                     mu: torch.Tensor, sigma: torch.Tensor):
    emit = gaussian_log_prob_diag(y, mu, sigma)
    logpi = torch.log(pi.clamp_min(1e-12))
    logA = torch.log(A.clamp_min(1e-12))
    T, K = emit.shape

    la = torch.empty(T, K, device=y.device, dtype=y.dtype)
    la[0] = logpi + emit[0]
    for t in range(1, T):
        la[t] = emit[t] + torch.logsumexp(la[t-1][:, None] + logA, dim=0)
    ll = torch.logsumexp(la[-1], dim=0)

    lb = torch.zeros(T, K, device=y.device, dtype=y.dtype)
    for t in range(T-2, -1, -1):
        lb[t] = torch.logsumexp(logA + emit[t+1][None, :] + lb[t+1][None, :], dim=1)

    gamma = torch.softmax(la + lb, dim=1)
    xi_sum = torch.zeros(K, K, device=y.device, dtype=y.dtype)
    for t in range(T-1):
        lxi = la[t][:, None] + logA + emit[t+1][None, :] + lb[t+1][None, :]
        lxi = lxi - torch.logsumexp(lxi.reshape(-1), dim=0)
        xi_sum += torch.exp(lxi)
    return ll, gamma, xi_sum

@torch.no_grad()
def viterbi(y: torch.Tensor, pi: torch.Tensor, A: torch.Tensor,
            mu: torch.Tensor, sigma: torch.Tensor) -> np.ndarray:
    emit = gaussian_log_prob_diag(y, mu, sigma)
    logpi = torch.log(pi.clamp_min(1e-12))
    logA = torch.log(A.clamp_min(1e-12))
    T, K = emit.shape
    delta = logpi + emit[0]
    psi = torch.zeros(T, K, dtype=torch.long, device=y.device)
    for t in range(1, T):
        vals = delta[:, None] + logA
        best, idx = vals.max(dim=0)
        delta = best + emit[t]
        psi[t] = idx
    path = torch.zeros(T, dtype=torch.long, device=y.device)
    path[-1] = torch.argmax(delta)
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]
    return path.cpu().numpy()

def empirical_path_features(path: np.ndarray, K: int):
    T = len(path)
    fo = np.array([(path == k).mean() for k in range(K)], dtype=float)
    dwell = np.zeros(K, dtype=float)
    intervals = np.zeros(K, dtype=float)
    starts = {k: [] for k in range(K)}
    runs = {k: [] for k in range(K)}
    if T:
        start = 0
        for t in range(1, T+1):
            if t == T or path[t] != path[start]:
                k = int(path[start])
                runs[k].append(t-start)
                starts[k].append(start)
                start = t
    for k in range(K):
        if runs[k]:
            dwell[k] = float(np.mean(runs[k]))
        if len(starts[k]) >= 2:
            intervals[k] = float(np.mean(np.diff(starts[k])))
    counts = np.zeros((K, K), dtype=float)
    for a, b in zip(path[:-1], path[1:]):
        counts[int(a), int(b)] += 1.0
    row = counts.sum(axis=1, keepdims=True)
    Aemp = np.divide(counts, row, out=np.zeros_like(counts), where=row > 0)
    selfp = np.diag(Aemp)
    occ = fo / max(fo.sum(), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        logA = np.where(Aemp > 0, np.log(Aemp), 0.0)
    entropy_rate = -float(np.sum(occ[:, None] * Aemp * logA))
    switch_rate = float(np.mean(path[1:] != path[:-1])) if T > 1 else 0.0
    return fo, dwell, selfp, intervals, entropy_rate, switch_rate

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json
import math

import numpy as np
import pandas as pd
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoNormal, AutoLowRankMultivariateNormal
from pyro.infer.autoguide.initialization import init_to_value
from pyro.optim import ClippedAdam
from sklearn.cluster import MiniBatchKMeans



def pc_rate(U: float, alpha: float) -> float:
    """PC-inspired exponential shrinkage: P(tau > U) = alpha.

    Tail calibration alone does not establish a KLD-derived PC prior for a
    multidimensional transition-logit block. See AUDIT.md.
    """
    if U <= 0:
        raise ValueError("U must be > 0.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0,1).")
    return -math.log(alpha) / U


def stationary_probs(A: torch.Tensor, n_iter: int = 128) -> torch.Tensor:
    """Differentiable power-iteration stationary distribution."""
    K = A.shape[-1]
    p = torch.full(
        A.shape[:-2] + (K,),
        1.0 / K,
        dtype=A.dtype,
        device=A.device,
    )
    for _ in range(n_iter):
        p = torch.einsum("...k,...kl->...l", p, A)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return p


@dataclass
class HBHMMV22Config:
    K: int
    D: int
    sites: List[str]

    adapt_A: bool = True
    adapt_mu: bool = True

    # Main model: shared. Sensitivities: site / stationary.
    pi_mode: str = "shared"

    prior_scale_mu0: float = 1.5
    prior_scale_logits: float = 1.0
    sigma_lognormal_loc: float = -0.1
    sigma_lognormal_scale: float = 0.35

    # Block-specific PC-prior calibration:
    # P(tau_A > pc_U_A) = pc_alpha_A
    # P(tau_mu > pc_U_mu) = pc_alpha_mu
    pc_U_A: float = 0.75
    pc_alpha_A: float = 0.05
    pc_U_mu: float = 0.50
    pc_alpha_mu: float = 0.05
    pc_U_pi: float = 0.50
    pc_alpha_pi: float = 0.05

    guide_type: str = "lowrank"
    guide_rank: int = 20

    @property
    def S(self) -> int:
        return len(self.sites)


class HierBayesHMMV22:
    """
    Hierarchical Bayesian HMM with:
      - non-centered site random effects;
      - block-specific PC priors for transition/emission heterogeneity;
      - shared pi by default;
      - exact HMM marginal likelihood (state sequences integrated out).
    """

    def __init__(self, cfg: HBHMMV22Config):
        if cfg.pi_mode not in {"shared", "site", "stationary"}:
            raise ValueError("pi_mode must be one of: shared, site, stationary")
        self.cfg = cfg

    def model(self, batch_y=None, batch_site=None, ll_scale: float = 1.0):
        cfg = self.cfg
        K, D, S = cfg.K, cfg.D, cfg.S

        if batch_y is not None and len(batch_y) > 0:
            device = batch_y[0].device
            dtype = batch_y[0].dtype
        else:
            device = torch.device("cpu")
            dtype = torch.float32

        def zeros(*shape):
            return torch.zeros(*shape, device=device, dtype=dtype)

        def ones(*shape):
            return torch.ones(*shape, device=device, dtype=dtype)

        def scalar(x):
            return torch.tensor(float(x), device=device, dtype=dtype)

        # ---------- global/shared HMM parameters ----------
        mu0 = pyro.sample(
            "mu0",
            dist.Normal(
                zeros(K, D),
                cfg.prior_scale_mu0 * ones(K, D),
            ).to_event(2),
        )

        sigma = pyro.sample(
            "sigma",
            dist.LogNormal(
                cfg.sigma_lognormal_loc * ones(K, D),
                cfg.sigma_lognormal_scale * ones(K, D),
            ).to_event(2),
        )

        eta_pi0 = pyro.sample(
            "eta_pi0",
            dist.Normal(
                zeros(K - 1),
                cfg.prior_scale_logits * ones(K - 1),
            ).to_event(1),
        )

        eta_A0 = pyro.sample(
            "eta_A0",
            dist.Normal(
                zeros(K, K - 1),
                cfg.prior_scale_logits * ones(K, K - 1),
            ).to_event(2),
        )

        A0 = logits_to_probs(eta_A0)

        # ---------- transition random effects ----------
        if cfg.adapt_A:
            rate_A = scalar(pc_rate(cfg.pc_U_A, cfg.pc_alpha_A))
            tau_A = pyro.sample(
                "tau_A",
                dist.Exponential(rate_A * ones(K)).to_event(1),
            )
            z_A = pyro.sample(
                "z_A",
                dist.Normal(
                    zeros(S, K, K - 1),
                    ones(S, K, K - 1),
                ).to_event(3),
            )
            delta_A = tau_A[None, :, None] * z_A
        else:
            delta_A = zeros(S, K, K - 1)

        A_s = logits_to_probs(eta_A0[None, :, :] + delta_A)

        # ---------- emission random effects ----------
        if cfg.adapt_mu:
            rate_mu = scalar(pc_rate(cfg.pc_U_mu, cfg.pc_alpha_mu))
            tau_mu = pyro.sample(
                "tau_mu",
                dist.Exponential(rate_mu * ones(K)).to_event(1),
            )
            z_mu = pyro.sample(
                "z_mu",
                dist.Normal(
                    zeros(S, K, D),
                    ones(S, K, D),
                ).to_event(3),
            )
            delta_mu = (
                tau_mu[None, :, None]
                * sigma[None, :, :]
                * z_mu
            )
        else:
            delta_mu = zeros(S, K, D)

        mu_s = mu0[None, :, :] + delta_mu

        # ---------- initial-state model ----------
        pi0 = logits_to_probs(eta_pi0)

        if cfg.pi_mode == "shared":
            pi_s = pi0[None, :].expand(S, K)

        elif cfg.pi_mode == "site":
            rate_pi = scalar(pc_rate(cfg.pc_U_pi, cfg.pc_alpha_pi))
            tau_pi = pyro.sample("tau_pi", dist.Exponential(rate_pi))
            z_pi = pyro.sample(
                "z_pi",
                dist.Normal(
                    zeros(S, K - 1),
                    ones(S, K - 1),
                ).to_event(2),
            )
            pi_s = logits_to_probs(
                eta_pi0[None, :] + tau_pi * z_pi
            )

        else:
            pi_s = stationary_probs(A_s)

        # ---------- exact marginal HMM likelihood ----------
        if batch_y is not None and len(batch_y) > 0:
            total = zeros(())
            for y, s in zip(batch_y, batch_site):
                s = int(s)
                total = total + hmm_loglik(
                    y,
                    pi_s[s],
                    A_s[s],
                    mu_s[s],
                    sigma,
                )
            pyro.factor("obs_ll", scalar(ll_scale) * total)

    def derive(self, latent: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        K, D, S = cfg.K, cfg.D, cfg.S

        mu0 = latent["mu0"]
        sigma = latent["sigma"]
        eta_pi0 = latent["eta_pi0"]
        eta_A0 = latent["eta_A0"]
        device, dtype = mu0.device, mu0.dtype

        A0 = logits_to_probs(eta_A0)
        pi0 = logits_to_probs(eta_pi0)

        if cfg.adapt_A:
            tau_A = latent["tau_A"]
            z_A = latent["z_A"]
            delta_A = tau_A[None, :, None] * z_A
        else:
            delta_A = torch.zeros(
                S, K, K - 1, device=device, dtype=dtype
            )
        A_s = logits_to_probs(eta_A0[None, :, :] + delta_A)

        if cfg.adapt_mu:
            tau_mu = latent["tau_mu"]
            z_mu = latent["z_mu"]
            delta_mu = (
                tau_mu[None, :, None]
                * sigma[None, :, :]
                * z_mu
            )
        else:
            delta_mu = torch.zeros(
                S, K, D, device=device, dtype=dtype
            )
        mu_s = mu0[None, :, :] + delta_mu

        if cfg.pi_mode == "shared":
            pi_s = pi0[None, :].expand(S, K)
        elif cfg.pi_mode == "site":
            tau_pi = latent["tau_pi"]
            z_pi = latent["z_pi"]
            pi_s = logits_to_probs(
                eta_pi0[None, :] + tau_pi * z_pi
            )
        else:
            pi_s = stationary_probs(A_s)

        out = {
            "mu0": mu0,
            "sigma": sigma,
            "eta_pi0": eta_pi0,
            "eta_A0": eta_A0,
            "pi0": stationary_probs(A0) if cfg.pi_mode == "stationary" else pi0,
            "A0": A0,
            "pi_s": pi_s,
            "A_s": A_s,
            "mu_s": mu_s,
        }
        for k in ["tau_A", "tau_mu", "tau_pi"]:
            if k in latent:
                out[k] = latent[k]
        return out


def reduced_logits_from_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    return np.log(p[..., :-1]) - np.log(p[..., -1:])


def kmeans_hmm_init_v22(
    seqs: Sequence[np.ndarray],
    cfg: HBHMMV22Config,
    seed: int = 20260917,
    max_points: int = 100000,
) -> Dict[str, torch.Tensor]:
    K, D, S = cfg.K, cfg.D, cfg.S
    rng = np.random.default_rng(seed)

    X = np.concatenate(seqs, axis=0)
    if X.shape[0] > max_points:
        X = X[rng.choice(X.shape[0], max_points, replace=False)]

    km = MiniBatchKMeans(
        n_clusters=K,
        batch_size=4096,
        random_state=seed,
        n_init="auto",
    )
    km.fit(X)

    mu0 = km.cluster_centers_.astype(np.float32)
    init_counts = np.ones(K, dtype=float)
    trans = np.ones((K, K), dtype=float)
    var_num = np.ones((K, D), dtype=float) * 1e-2
    var_den = np.ones(K, dtype=float) * 1e-2

    for y in seqs:
        z = km.predict(y)
        init_counts[z[0]] += 1
        for a, b in zip(z[:-1], z[1:]):
            trans[a, b] += 1
        for k in range(K):
            idx = (z == k)
            if idx.any():
                diff = y[idx] - mu0[k]
                var_num[k] += (diff * diff).sum(axis=0)
                var_den[k] += idx.sum()

    pi = init_counts / init_counts.sum()
    A = trans / trans.sum(axis=1, keepdims=True)
    sigma = np.sqrt(var_num / var_den[:, None])
    sigma = np.clip(sigma, 0.15, 3.0).astype(np.float32)

    vals = {
        "mu0": torch.tensor(mu0),
        "sigma": torch.tensor(sigma),
        "eta_pi0": torch.tensor(
            reduced_logits_from_probs(pi).astype(np.float32)
        ),
        "eta_A0": torch.tensor(
            reduced_logits_from_probs(A).astype(np.float32)
        ),
    }

    if cfg.adapt_A:
        vals["tau_A"] = torch.full((K,), 0.10)
        vals["z_A"] = torch.zeros(S, K, K - 1)

    if cfg.adapt_mu:
        vals["tau_mu"] = torch.full((K,), 0.05)
        vals["z_mu"] = torch.zeros(S, K, D)

    if cfg.pi_mode == "site":
        vals["tau_pi"] = torch.tensor(0.10)
        vals["z_pi"] = torch.zeros(S, K - 1)

    return vals


def filter_init_values(
    cfg: HBHMMV22Config,
    vals: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    keep = {"mu0", "sigma", "eta_pi0", "eta_A0"}
    if cfg.adapt_A:
        keep |= {"tau_A", "z_A"}
    if cfg.adapt_mu:
        keep |= {"tau_mu", "z_mu"}
    if cfg.pi_mode == "site":
        keep |= {"tau_pi", "z_pi"}
    return {k: v for k, v in vals.items() if k in keep}


def fit_hbhmm_v22(
    seqs: Sequence[np.ndarray],
    site_idx: Sequence[int],
    cfg: HBHMMV22Config,
    outdir: str | Path,
    steps: int = 1200,
    batch_size: int = 16,
    lr: float = 0.005,
    seed: int = 20260917,
    restarts: int = 3,
    device: str = "cpu",
    init_values: Optional[Dict[str, torch.Tensor]] = None,
    n_posterior_draws: int = 128,
):
    if min(steps, batch_size, restarts, n_posterior_draws) < 1 or lr <= 0:
        raise ValueError("steps/batch/restarts/draws/lr must be positive")
    if cfg.K < 2 or cfg.D < 1 or not cfg.sites or len(set(cfg.sites)) != cfg.S:
        raise ValueError("Invalid K/D/sites")
    if cfg.guide_type not in {"normal", "lowrank"}:
        raise ValueError("Unknown guide type")
    if any(np.asarray(x).ndim != 2 or len(x) < 1 or x.shape[1] != cfg.D or not np.isfinite(x).all() for x in seqs):
        raise ValueError("Sequences must be nonempty finite T x D arrays matching cfg.D")
    if any(int(s) != s or s < 0 or s >= cfg.S for s in site_idx):
        raise ValueError("Invalid site index")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if len(seqs) == 0:
        raise ValueError("No sequences were supplied.")
    if len(seqs) != len(site_idx):
        raise ValueError("seqs and site_idx have different lengths.")

    if device == "cuda" and not torch.cuda.is_available():
        print("[HBHMM-v2.2] CUDA unavailable; using CPU.")
        dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    tseqs = [
        torch.as_tensor(x, dtype=torch.float32, device=dev)
        for x in seqs
    ]
    site_idx = np.asarray(site_idx, dtype=int)
    N = len(tseqs)

    print(
        f"[HBHMM-v2.2] device={dev}; N={N}; "
        f"first={tuple(tseqs[0].shape)}"
    )

    best = None
    best_score = float("inf")
    restart_rows = []

    for rr in range(restarts):
        pyro.clear_param_store()
        pyro.set_rng_seed(int(seed + rr))

        model_obj = HierBayesHMMV22(cfg)

        vals = init_values
        if vals is None:
            vals = kmeans_hmm_init_v22(
                seqs, cfg, seed=seed + rr
            )
        vals = filter_init_values(cfg, vals)
        vals = {
            k: v.detach().clone().to(dev)
            for k, v in vals.items()
        }

        if cfg.guide_type == "lowrank":
            guide = AutoLowRankMultivariateNormal(
                model_obj.model,
                rank=cfg.guide_rank,
                init_loc_fn=init_to_value(values=vals),
            )
        else:
            guide = AutoNormal(
                model_obj.model,
                init_loc_fn=init_to_value(values=vals),
            )

        svi = SVI(
            model_obj.model,
            guide,
            ClippedAdam({
                "lr": lr,
                "clip_norm": 10.0,
                "lrd": 0.9995,
            }),
            loss=Trace_ELBO(num_particles=1),
        )

        rng = np.random.default_rng(seed + 10000 * rr)
        losses = []

        for step in range(steps):
            b = min(batch_size, N)
            idx = rng.choice(N, size=b, replace=False)
            by = [tseqs[i] for i in idx]
            bs = [int(site_idx[i]) for i in idx]
            scale = float(N) / float(b)

            loss = float(svi.step(by, bs, scale))
            if not np.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at restart={rr+1}, step={step+1}"
                )
            losses.append(loss)

            if step == 0 or (step + 1) % 200 == 0:
                tail = float(
                    np.mean(losses[-min(100, len(losses)):])
                )
                print(
                    f"[restart {rr+1}/{restarts}] "
                    f"step={step+1} mean_loss={tail:.3f}"
                )

        # Compare restarts with the SAME full-data objective, not minibatch tails.
        with torch.no_grad():
            score = float(Trace_ELBO(num_particles=8).loss(model_obj.model, guide, tseqs, site_idx.tolist(), 1.0))

        # Simple convergence diagnostic: compare previous and final 100-step means.
        if len(losses) >= 200:
            prev100 = float(np.mean(losses[-200:-100]))
            last100 = float(np.mean(losses[-100:]))
            rel_tail_change = (last100 - prev100) / max(abs(prev100), 1e-12)
        else:
            prev100 = np.nan
            last100 = float(np.mean(losses))
            rel_tail_change = np.nan

        restart_rows.append({
            "restart": rr + 1,
            "full_data_negative_elbo_8_particles": score,
            "previous100_mean": prev100,
            "last100_mean": last100,
            "relative_tail_change": rel_tail_change,
        })

        with torch.no_grad():
            median = {
                k: v.detach().cpu().clone()
                for k, v in guide.median().items()
            }
            draws = []
            for _ in range(n_posterior_draws):
                s = guide()
                draws.append({
                    k: v.detach().cpu().clone()
                    for k, v in s.items()
                })
            draw_dict = {
                k: torch.stack([d[k] for d in draws], dim=0)
                for k in draws[0]
            }

        if score < best_score:
            best_score = score
            best = {
                "restart": rr + 1,
                "median": median,
                "draws": draw_dict,
                "losses": list(losses),
                "relative_tail_change": rel_tail_change,
            }

    if best is None:
        raise RuntimeError("No successful restart.")

    torch.save(best["median"], outdir / "posterior_median.pt")
    torch.save(best["draws"], outdir / "posterior_draws.pt")

    pd.DataFrame({
        "step": np.arange(1, len(best["losses"]) + 1),
        "loss": best["losses"],
    }).to_csv(outdir / "train_history.csv", index=False)

    pd.DataFrame(restart_rows).to_csv(
        outdir / "restart_summary.csv", index=False
    )

    with open(outdir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    with open(outdir / "fit_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_restart": int(best["restart"]),
            "best_full_data_negative_elbo_8_particles": float(best_score),
            "best_relative_tail_change":
                float(best["relative_tail_change"])
                if np.isfinite(best["relative_tail_change"])
                else None,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "restarts": int(restarts),
            "posterior_draws": int(n_posterior_draws),
            "device": str(dev),
        }, f, ensure_ascii=False, indent=2)

    print(
        f"[HBHMM-v2.2] saved {outdir}; "
        f"best restart={best['restart']}; "
        f"full-data negative ELBO={best_score:.3f}"
    )


def load_cfg_v22(fitdir: str | Path) -> HBHMMV22Config:
    with open(Path(fitdir) / "config.json", "r", encoding="utf-8") as f:
        return HBHMMV22Config(**json.load(f))


def load_draws_v22(
    fitdir: str | Path,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    d = torch.load(
        Path(fitdir) / "posterior_draws.pt",
        map_location=device,
        weights_only=True,
    )
    return {k: v.to(device) for k, v in d.items()}


def derived_draws_v22(
    fitdir: str | Path,
    device: str = "cpu",
    max_draws: Optional[int] = None,
):
    cfg = load_cfg_v22(fitdir)
    model = HierBayesHMMV22(cfg)
    d = load_draws_v22(fitdir, device=device)

    M = next(iter(d.values())).shape[0]
    if max_draws is not None:
        M = min(M, int(max_draws))

    out = []
    for m in range(M):
        latent = {k: v[m] for k, v in d.items()}
        out.append(model.derive(latent))
    return cfg, out
