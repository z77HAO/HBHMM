"""Batched frozen-global HMM responsibilities, without fitting or state adaptation.

This file deliberately has no imports from the hbhmm package. Recovery tools can
load it independently of the implementation that produced a saved model.
All calculations use CPU float64; the original sequence order is preserved.
"""
from __future__ import annotations

import math
import operator

import numpy as np
import torch


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive integer')
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if result < 1:
        raise ValueError(f'{name} must be a positive integer')
    return result


def _double(value, name):
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f'{name} must be real numeric data')
        result = value.detach().to(device='cpu', dtype=torch.float64)
    else:
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be real numeric data')
        # A copy supports negative-stride and read-only NumPy inputs safely.
        result = torch.from_numpy(np.array(array, dtype=np.float64, order='C', copy=True))
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f'{name} contains NaN or Inf')
    return result


def _probabilities(value, axis, name):
    if bool(((value < 0) | (value > 1)).any()):
        raise ValueError(f'{name} must contain probabilities in [0,1]')
    # Saved float32 softmax vectors need a tolerance after conversion to double.
    sums = value.sum(dim=axis)
    if not bool(torch.allclose(sums, torch.ones_like(sums), rtol=1e-6, atol=1e-6)):
        raise ValueError(f'{name} probability rows must sum to one')


def _gamma_sum(y, pi, transition, means, scales):
    """Sum responsibilities over this draw chunk, not an unweighted chunk mean."""
    # y: B,T,D; draw parameters: M,K or M,K,K or M,K,D.
    # Direct differences avoid the cancellation in expanded quadratic forms.
    residual = y[None, :, :, None, :] - means[:, None, None, :, :]
    residual.div_(scales[:, None, None, :, :])
    residual.square_()
    residual.add_(2 * scales.log()[:, None, None, :, :])
    residual.add_(math.log(2 * math.pi))
    emission = residual.sum(dim=-1).mul_(-0.5)
    del residual
    if not bool(torch.isfinite(emission).all()):
        raise FloatingPointError('Gaussian emission overflow; check input magnitudes and scales')
    log_pi = pi.clamp_min(1e-12).log()
    log_transition = transition.clamp_min(1e-12).log()
    m, b, t, k = emission.shape
    alpha = torch.empty((m, b, t, k), dtype=torch.float64)
    alpha[:, :, 0, :] = log_pi[:, None, :] + emission[:, :, 0, :]
    for time in range(1, t):
        alpha[:, :, time, :] = emission[:, :, time, :] + torch.logsumexp(
            alpha[:, :, time-1, :, None] + log_transition[:, None, :, :], dim=-2)
    # Only the current beta vector is needed. No transition xi is computed.
    beta = torch.zeros((m, b, k), dtype=torch.float64)
    responsibility_sum = torch.empty((b, t, k), dtype=torch.float64)
    for time in range(t-1, -1, -1):
        responsibility_sum[:, time, :] = torch.softmax(
            alpha[:, :, time, :] + beta, dim=-1).sum(dim=0)
        if time:
            beta = torch.logsumexp(log_transition[:, None, :, :]
                + emission[:, :, time, None, :] + beta[:, :, None, :], dim=-1)
    return responsibility_sum


@torch.no_grad()
def decode_global(seqs, draws, draw_chunk=16, subject_batch=8):
    """Return posterior-mean global responsibilities as float64 T x K arrays.

    Each draw must contain ``pi0`` (K), ``A0`` (K,K), ``mu0`` (K,D), and
    ``sigma`` (K,D; standard deviations). All subjects use those same global
    parameters. No source-site-specific parameters, labels, or fitted transforms
    are used here. Responsibilities are averaged over draws before any nonlinear
    feature summary. Temporal sequences remain independent, including T=1.

    Sequences are grouped by length only to batch arithmetic; their input order
    is restored in the returned list. Chunks are accumulated by draw count, so
    a final shorter chunk receives its correct weight. Empty seqs returns [].
    """
    draw_chunk = _positive_integer(draw_chunk, 'draw_chunk')
    subject_batch = _positive_integer(subject_batch, 'subject_batch')
    try:
        draws = list(draws)
        seqs = list(seqs)
    except TypeError as exc:
        raise ValueError('seqs and draws must be iterable collections') from exc
    if not draws:
        raise ValueError('At least one posterior draw is required')
    prepared = []
    shape = None
    for index, draw in enumerate(draws):
        if not isinstance(draw, dict):
            raise ValueError(f'draw {index} must be a dictionary')
        missing = {'pi0', 'A0', 'mu0', 'sigma'} - set(draw)
        if missing:
            raise ValueError(f'draw {index} missing {sorted(missing)}')
        pi = _double(draw['pi0'], f'draw {index} pi0')
        transition = _double(draw['A0'], f'draw {index} A0')
        means = _double(draw['mu0'], f'draw {index} mu0')
        scales = _double(draw['sigma'], f'draw {index} sigma')
        if means.ndim != 2 or min(means.shape) < 1:
            raise ValueError('mu0 must have nonempty shape K x D')
        k, d = means.shape
        if pi.shape != (k,) or transition.shape != (k, k) or scales.shape != (k, d):
            raise ValueError(f'draw {index} has inconsistent parameter dimensions')
        if shape is None:
            shape = (k, d)
        elif shape != (k, d):
            raise ValueError('Posterior draws have inconsistent K or D')
        _probabilities(pi, 0, f'draw {index} pi0')
        _probabilities(transition, 1, f'draw {index} A0')
        if bool((scales <= 0).any()):
            raise ValueError('sigma standard deviations must be strictly positive')
        prepared.append((pi, transition, means, scales))
    pi, transition, means, scales = [torch.stack(values) for values in zip(*prepared)]
    groups = {}
    inputs = []
    for index, sequence in enumerate(seqs):
        y = _double(sequence, f'sequence {index}')
        if y.ndim != 2 or y.shape[0] < 1 or y.shape[1] != shape[1]:
            raise ValueError(f'sequence {index} must have nonempty shape T x {shape[1]}')
        inputs.append(y)
        groups.setdefault(len(y), []).append(index)
    results = [None] * len(inputs)
    total_draws = len(draws)
    for indices in groups.values():
        for start in range(0, len(indices), subject_batch):
            selected = indices[start:start+subject_batch]
            y = torch.stack([inputs[index] for index in selected])
            total = torch.zeros((len(selected), y.shape[1], shape[0]), dtype=torch.float64)
            for first in range(0, total_draws, draw_chunk):
                last = min(first+draw_chunk, total_draws)
                total.add_(_gamma_sum(y, pi[first:last], transition[first:last],
                    means[first:last], scales[first:last]))
            total.div_(total_draws)
            if not bool(torch.isfinite(total).all()) or bool((total < 0).any()):
                raise FloatingPointError('Nonfinite or negative HMM responsibilities')
            row_sum = total.sum(dim=-1, keepdim=True)
            if bool((row_sum <= 0).any()):
                raise FloatingPointError('Zero-sum HMM responsibility row')
            total.div_(row_sum)
            for local, original in enumerate(selected):
                results[original] = total[local].numpy().copy()
    return results
