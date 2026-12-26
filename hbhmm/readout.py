"""Source-fitted feature readouts and explicitly weighted linear classifiers.

This module changes only classification features/loss, not the HBHMM posterior.
No recipe applies another StandardScaler after block weighting.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import temporal_summary, _weighted_state_block


def _matrix(value, name):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2D matrix")
    return x


def raw_blocks(gammas, observations, static_fc):
    """Return unscaled soft/temporal/spatial/static matrices in subject order.

    static_fc is the caller's precomputed original-ROI Fisher Pearson vector.
    This function does not estimate or transform static connectivity.
    """
    gammas, observations = list(gammas), list(observations)
    if not gammas or len(gammas) != len(observations):
        raise ValueError("Gammas and observations require the same positive subject count")
    static = _matrix(static_fc, "static_fc")
    if len(static) != len(gammas):
        raise ValueError("Static and dynamic subject counts differ")
    temporal, spatial = [], []
    k_expected = d_expected = None
    for index, (gamma, observation) in enumerate(zip(gammas, observations)):
        g = _matrix(gamma, f"gamma[{index}]")
        y = _matrix(observation, f"observation[{index}]")
        if len(g) != len(y):
            raise ValueError("Observation and state sequence lengths differ")
        if np.any(g < 0) or np.any(g > 1) or not np.allclose(g.sum(axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError("State responsibilities must be normalized nonnegative probabilities")
        if k_expected is None:
            k_expected, d_expected = g.shape[1], y.shape[1]
        if g.shape[1] != k_expected or y.shape[1] != d_expected:
            raise ValueError("All subjects must share state and observation dimensions")
        values, _ = temporal_summary(g)
        temporal.append(values)
        spatial.append(_weighted_state_block(y, g, "mean_diagvar"))
    temporal = np.vstack(temporal)
    indices = np.arange(6 * k_expected).reshape(k_expected, 6)[:, :3].ravel()
    result = dict(soft=temporal[:, indices].copy(), temporal=temporal,
        spatial=np.vstack(spatial), static=static.copy())
    _validated_blocks(result)
    return result


def _validated_blocks(blocks):
    if not isinstance(blocks, dict) or set(blocks) != {"soft", "temporal", "spatial", "static"}:
        raise ValueError("Blocks must contain exactly soft, temporal, spatial and static")
    arrays = {key: _matrix(value, key) for key, value in blocks.items()}
    if len({len(value) for value in arrays.values()}) != 1:
        raise ValueError("All blocks require the same subject count")
    return arrays


class ReadoutTransformer:
    """Fit on source subjects once, then apply frozen transforms to any subjects."""

    def __init__(self, spatial_pca=20, seed=42, fusion_alpha=.5):
        if isinstance(spatial_pca, bool) or not isinstance(spatial_pca, Integral) or spatial_pca < 1:
            raise ValueError("spatial_pca must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 2**32-1]")
        if isinstance(fusion_alpha, bool) or not isinstance(fusion_alpha, Real) or not math.isfinite(fusion_alpha) or not 0 <= fusion_alpha <= 1:
            raise ValueError("fusion_alpha must be finite and in [0,1]")
        self.spatial_pca = int(spatial_pca)
        self.seed = int(seed)
        self.fusion_alpha = float(fusion_alpha)
        self._fitted = False

    def fit(self, blocks):
        self._fitted = False
        arrays = _validated_blocks(blocks)
        n = len(arrays["soft"])
        if n < 2:
            raise ValueError("Spatial PCA requires at least two source subjects")
        self.input_dims_ = {key: value.shape[1] for key, value in arrays.items()}
        self.soft_scaler_ = StandardScaler().fit(arrays["soft"])
        self.static_scaler_ = StandardScaler().fit(arrays["static"])
        self.spatial_scaler_ = StandardScaler().fit(arrays["spatial"])
        spatial = self.spatial_scaler_.transform(arrays["spatial"])
        nc = min(self.spatial_pca, n - 1, spatial.shape[1])
        self.spatial_pca_ = PCA(n_components=nc, svd_solver="randomized", random_state=self.seed)
        # Use fit then transform for both source and target; do not use PCA.fit_transform.
        self.spatial_pca_.fit(spatial)
        components = self.spatial_pca_.transform(spatial)
        dynamic = np.c_[arrays["temporal"], components]
        self.dynamic_scaler_ = StandardScaler().fit(dynamic)
        self.output_dims_ = dict(soft=self.input_dims_["soft"],
            dynamic=dynamic.shape[1], static=self.input_dims_["static"])
        self.output_dims_["fusion_soft"] = self.output_dims_["soft"] + self.output_dims_["static"]
        self.output_dims_["fusion_dynamic"] = self.output_dims_["dynamic"] + self.output_dims_["static"]
        self.n_source_subjects_ = n
        self._fitted = True
        return self

    def transform(self, blocks):
        if not self._fitted:
            raise RuntimeError("ReadoutTransformer must be fitted on source subjects first")
        arrays = _validated_blocks(blocks)
        if {key: value.shape[1] for key, value in arrays.items()} != self.input_dims_:
            raise ValueError("Readout dimensions differ from the fitted source blocks")
        soft = self.soft_scaler_.transform(arrays["soft"])
        static = self.static_scaler_.transform(arrays["static"])
        spatial = self.spatial_scaler_.transform(arrays["spatial"])
        components = self.spatial_pca_.transform(spatial)
        dynamic = self.dynamic_scaler_.transform(np.c_[arrays["temporal"], components])
        soft /= math.sqrt(self.output_dims_["soft"])
        dynamic /= math.sqrt(self.output_dims_["dynamic"])
        static /= math.sqrt(self.output_dims_["static"])
        a, b = math.sqrt(self.fusion_alpha), math.sqrt(1 - self.fusion_alpha)
        result = dict(soft=soft, dynamic=dynamic, static=static,
            fusion_soft=np.c_[a * soft, b * static],
            fusion_dynamic=np.c_[a * dynamic, b * static])
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Nonfinite transformed classification features")
        return result


def classification_weights(y, sites, weighting):
    """Return weights summing to N; all source sites must contain both classes."""
    labels = np.asarray(y)
    site_values = np.asarray(sites, dtype=object)
    if labels.ndim != 1 or site_values.ndim != 1 or len(labels) != len(site_values) or not len(labels):
        raise ValueError("y/sites must be aligned nonempty 1D arrays")
    try:
        numeric = labels.astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Labels must be binary 0/1") from exc
    if not np.isfinite(numeric).all() or set(numeric.tolist()) != {0., 1.}:
        raise ValueError("Both binary labels 0/1 are required")
    if any(value is None or str(value).strip() == "" or (isinstance(value, Real) and not math.isfinite(value)) for value in site_values):
        raise ValueError("Source site IDs must be nonempty and finite")
    site_values = np.array([str(value) for value in site_values], dtype=str)
    labels = numeric.astype(int)
    unique_sites = np.unique(site_values)
    if weighting not in {"class", "site_class"}:
        raise ValueError("weighting must be class or site_class")
    for site in unique_sites:
        if set(labels[site_values == site].tolist()) != {0, 1}:
            raise ValueError(f"Source site {site} must contain both classes")
    n = len(labels)
    weights = np.empty(n, dtype=np.float64)
    if weighting == "class":
        for label in [0, 1]:
            mask = labels == label
            weights[mask] = n / (2 * mask.sum())
    else:
        for site in unique_sites:
            for label in [0, 1]:
                mask = (site_values == site) & (labels == label)
                weights[mask] = n / (2 * len(unique_sites) * mask.sum())
    weights *= n / weights.sum()
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid classification weights")
    return weights


def fit_classifier(X, y, sites, C, weighting, seed):
    """Fit weighted L2 logistic regression directly, with no post-fusion scaler."""
    x = _matrix(X, "X")
    weights = classification_weights(y, sites, weighting)
    if len(weights) != len(x):
        raise ValueError("Feature/label subject counts differ")
    if isinstance(C, bool) or not isinstance(C, Real) or not math.isfinite(C) or C <= 0:
        raise ValueError("C must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32-1]")
    model = LogisticRegression(C=float(C), solver="liblinear", class_weight=None,
        dual=bool(x.shape[1] > x.shape[0]), tol=1e-5, max_iter=5000, random_state=int(seed))
    model.fit(x, np.asarray(y, dtype=float).astype(int), sample_weight=weights)
    probability = model.predict_proba(x)
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1) or not np.allclose(probability.sum(axis=1), 1):
        raise FloatingPointError("Classifier produced invalid training probabilities")
    model.training_weights_ = weights.copy()
    model.training_weighting_ = weighting
    return model
