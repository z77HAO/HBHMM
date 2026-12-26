from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    dataset: str
    site: str
    group: str
    label: int
    path: str
    n_timepoints: int
    n_rois: int


def _natural_key(text: str):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(text))]


def _infer_time_by_roi(x: np.ndarray, n_rois: int = 90) -> np.ndarray:
    x = np.asarray(x)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2-D array, got {x.shape}")
    if x.shape == (n_rois, n_rois):
        raise ValueError("Ambiguous square time/ROI array; supply unambiguous T x ROI data")
    if x.shape[1] == n_rois:
        y = x
    elif x.shape[0] == n_rois:
        y = x.T
    else:
        raise ValueError(
            f"Cannot infer T x ROI orientation from {x.shape}; expected one dimension={n_rois}"
        )
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Input contains NaN/Inf")
    return y


def load_timeseries(record_or_path: SubjectRecord | str | Path, n_rois: int = 90) -> np.ndarray:
    path = record_or_path.path if isinstance(record_or_path, SubjectRecord) else str(record_or_path)
    x = _infer_time_by_roi(np.load(path, allow_pickle=False), n_rois=record_or_path.n_rois if isinstance(record_or_path, SubjectRecord) else n_rois)
    if isinstance(record_or_path, SubjectRecord) and x.shape != (record_or_path.n_timepoints,record_or_path.n_rois):
        raise ValueError('Scan shape changed since manifest creation; rerun prepare')
    return x


def _discover_rest_site_dirs(root: Path) -> list[Path]:
    """REST layout expected by this project.

    <root>/rest_meta_fmri_S1/{HC,MDD}/*.npy
    <root>/rest_meta_fmri_S10/{HC,MDD}/*.npy
    ...

    Matching is case-insensitive for the 'rest_meta_fmri_' prefix, while the site
    suffix is preserved and normalized to begin with 'S'.
    """
    candidates = [
        p for p in root.iterdir()
        if p.is_dir() and p.name.lower().startswith("rest_meta_fmri_")
    ]
    return sorted(candidates, key=lambda p: _natural_key(p.name))


def _rest_site_name(site_dir: Path) -> str:
    prefix = "rest_meta_fmri_"
    name = site_dir.name
    suffix = name[len(prefix):] if name.lower().startswith(prefix) else name
    suffix = suffix.strip()
    if not suffix:
        raise ValueError(f"Cannot parse REST site name from folder: {site_dir}")
    if not suffix.upper().startswith("S"):
        suffix = f"S{suffix}"
    return suffix.upper()


def _discover_srpbs_site_dirs(root: Path) -> list[Path]:
    """SRPBS layout expected by this project.

    <root>/COI/{HC,MDD}/*.npy
    <root>/HKH/{HC,MDD}/*.npy
    <root>/HRC/{HC,MDD}/*.npy
    <root>/HUH/{HC,MDD}/*.npy
    <root>/KUT/{HC,MDD}/*.npy
    <root>/UTO/{HC,MDD}/*.npy

    Any direct child containing HC and/or MDD is accepted; unrelated directories
    are ignored rather than being interpreted as sites.
    """
    candidates = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        if (p / "HC").is_dir() or (p / "MDD").is_dir():
            candidates.append(p)
    return sorted(candidates, key=lambda p: _natural_key(p.name))


def _iter_group_npy(group_dir: Path):
    # Current datasets store files directly in HC/MDD. rglob also tolerates a
    # future extra subject subfolder without changing the protocol.
    return sorted(group_dir.rglob("*.npy"), key=lambda p: _natural_key(str(p)))


def discover_dataset(
    root: str | Path,
    dataset: str,
    n_rois: int = 90,
    min_timepoints: int = 50,
) -> list[SubjectRecord]:
    root = Path(root).expanduser().resolve()
    ds = dataset.lower().strip()
    if ds not in {"rest", "srpbs"}:
        raise ValueError("dataset must be 'rest' or 'srpbs'")
    if not root.exists():
        raise FileNotFoundError(root)
    if not root.is_dir():
        raise NotADirectoryError(root)

    if ds == "rest":
        site_dirs = _discover_rest_site_dirs(root)
        if not site_dirs:
            raise RuntimeError(
                "No REST site folders found. Expected e.g. "
                f"{root / 'rest_meta_fmri_S1' / 'HC'} and "
                f"{root / 'rest_meta_fmri_S1' / 'MDD'}"
            )
        get_site = _rest_site_name
    else:
        site_dirs = _discover_srpbs_site_dirs(root)
        if not site_dirs:
            raise RuntimeError(
                "No SRPBS site folders found. Expected e.g. "
                f"{root / 'COI' / 'HC'} and {root / 'COI' / 'MDD'}"
            )
        get_site = lambda p: p.name.upper()

    records: list[SubjectRecord] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    for sdir in site_dirs:
        site = get_site(sdir)
        for group, label in [("HC", 0), ("MDD", 1)]:
            gdir = sdir / group
            if not gdir.is_dir():
                continue
            for fp in _iter_group_npy(gdir):
                try:
                    x = _infer_time_by_roi(
                        np.load(fp, mmap_mode="r", allow_pickle=False), n_rois=n_rois
                    )
                except Exception as exc:
                    errors.append(f"{fp}: {exc}")
                    continue
                if x.shape[0] < int(min_timepoints):
                    errors.append(
                        f"{fp}: only {x.shape[0]} time points (<{min_timepoints})"
                    )
                    continue

                # Include site and relative path below the group folder so IDs stay
                # unique even if two sites reuse the same filename.
                rel = fp.relative_to(gdir).with_suffix("")
                rel_token = "__".join(rel.parts)
                sid = f"{site}::{group}::{rel_token}"
                if sid in seen_ids:
                    raise RuntimeError(f"Duplicate subject_id generated: {sid}")
                seen_ids.add(sid)

                records.append(
                    SubjectRecord(
                        subject_id=sid,
                        dataset=ds,
                        site=site,
                        group=group,
                        label=label,
                        path=str(fp.resolve()),
                        n_timepoints=int(x.shape[0]),
                        n_rois=int(x.shape[1]),
                    )
                )

    if errors:
        raise ValueError("Invalid input scans (no silent exclusions):\n" + "\n".join(errors))
    if not records:
        detail = "\n".join(errors[:20])
        raise RuntimeError(f"No valid subjects found under {root}.\n{detail}")
    return records


def dataset_audit_frame(records: Sequence[SubjectRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append(
            {
                "dataset": r.dataset,
                "site": r.site,
                "group": r.group,
                "subject_id": r.subject_id,
                "path": r.path,
                "n_timepoints": r.n_timepoints,
                "n_rois": r.n_rois,
            }
        )
    return pd.DataFrame(rows)


def validate_loso_dataset(records: Sequence[SubjectRecord]) -> None:
    """Fail early when a site cannot support binary LOSO evaluation."""
    df = dataset_audit_frame(records)
    problems = []
    if df.site.nunique() < 2:
        problems.append("LOSO requires at least two sites")
    for site, g in df.groupby("site"):
        groups = set(g["group"].astype(str))
        missing = {"HC", "MDD"} - groups
        if missing:
            problems.append(f"{site}: missing group(s) {sorted(missing)}")
        if g["subject_id"].duplicated().any():
            problems.append(f"{site}: duplicate subject_id")
    if problems:
        raise RuntimeError(
            "Dataset is not valid for the intended binary LOSO benchmark:\n- "
            + "\n- ".join(problems)
        )


def save_manifest(records: Sequence[SubjectRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in records]).to_csv(path, index=False)


def load_manifest(path: str | Path) -> list[SubjectRecord]:
    df = pd.read_csv(path, dtype={"subject_id":str,"dataset":str,"site":str,"group":str,"path":str})
    if df.subject_id.duplicated().any() or df.path.duplicated().any():
        raise ValueError("Duplicate subject IDs or paths")
    if not all((g == "MDD" and y == 1) or (g == "HC" and y == 0) for g,y in zip(df.group,df.label)):
        raise ValueError("Diagnosis/label mismatch")
    return [SubjectRecord(**x) for x in df.to_dict("records")]


def participant_center(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float) - np.mean(x, axis=0, keepdims=True)


def participant_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, float)
    m = x.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True)
    return (x - m) / np.maximum(s, eps)


def safe_corrcoef(x: np.ndarray, eps: float = 1e-12, return_valid: bool = False):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("safe_corrcoef expects finite T x P input")
    xc = x - x.mean(axis=0, keepdims=True)
    ss = np.sqrt(np.sum(xc * xc, axis=0))
    valid = ss > eps
    denom = np.outer(ss, ss)
    c = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    ok = denom > eps ** 2
    numer = xc.T @ xc
    c[ok] = numer[ok] / denom[ok]
    c = np.clip(c, -1.0, 1.0)
    ii = np.arange(c.shape[0])
    c[ii[valid], ii[valid]] = 1.0
    return (c, valid) if return_valid else c


class WeightedSitePCA:
    """PCA of a population covariance with equal source-site mass.

    Each observed TR has weight 1/(number_of_sites * TRs_in_its_site).
    The covariance and explained_variance_ use this population weighting, not
    sklearn's unweighted n-1 convention. n_samples_ counts included TRs, which
    are temporally dependent observations, not independent statistical samples.
    """

    def __init__(self, n_components: int):
        self.n_components = int(n_components)

    def fit_site_moments(self, counts, sums, cross_products):
        sites = sorted(counts, key=_natural_key)
        if not sites or any(int(counts[s]) < 1 for s in sites):
            raise ValueError('Weighted PCA needs nonempty source sites')
        total = sum(int(counts[s]) for s in sites)
        p = len(sums[sites[0]])
        nc = self.n_components
        if not 1 <= nc <= min(p, total - 1):
            raise ValueError(f'Requested D={nc} exceeds weighted PCA input {(total,p)}')
        self.mean_ = np.mean([np.asarray(sums[s],float) / counts[s] for s in sites],axis=0)
        second = np.mean([np.asarray(cross_products[s],float) / counts[s] for s in sites],axis=0)
        covariance = second - np.outer(self.mean_,self.mean_)
        covariance = (covariance + covariance.T) / 2
        eigvals, vectors = np.linalg.eigh(covariance)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order],0.0)
        components = vectors[:,order[:nc]].T
        # Deterministic signs facilitate reproducible saved bases and tests.
        signs = np.sign(components[np.arange(nc),np.argmax(np.abs(components),axis=1)])
        components *= np.where(signs == 0,1,signs)[:,None]
        self.components_ = components
        self.explained_variance_ = eigvals[:nc]
        total_variance = float(eigvals.sum())
        self.explained_variance_ratio_ = (eigvals[:nc] / total_variance
            if total_variance > 0 else np.zeros(nc))
        self.noise_variance_ = float(eigvals[nc:].mean()) if nc < p else 0.0
        self.singular_values_ = np.sqrt(total * self.explained_variance_)
        self.n_components_ = nc
        self.n_samples_ = total
        self.n_features_in_ = p
        self.site_timepoints_ = {s:int(counts[s]) for s in sites}
        self.site_weights_ = {s:1/len(sites) for s in sites}
        self.covariance_ = covariance
        return self

    def transform(self, X):
        if not hasattr(self,'components_'):
            raise RuntimeError('WeightedSitePCA not fitted')
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Expected finite T x fitted-ROI input')
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return np.asarray(Z,dtype=np.float64) @ self.components_ + self.mean_


class SourceOnlyPCATransform:
    """Within-subject normalization, then source-only PCA and frozen scaling."""

    def __init__(self, n_components: int = 60, max_timepoints_per_site: int = 20000, seed: int = 42,
                 subject_normalization: str = 'center',
                 pca_site_sampling: str = 'balanced_subsample'):
        self.n_components = int(n_components)
        self.max_timepoints_per_site = int(max_timepoints_per_site)
        self.seed = int(seed)
        if subject_normalization not in {'center','zscore'}:
            raise ValueError('subject_normalization must be center or zscore')
        self.subject_normalization = subject_normalization
        if pca_site_sampling not in {'balanced_subsample','weighted_all'}:
            raise ValueError('pca_site_sampling must be balanced_subsample or weighted_all')
        self.pca_site_sampling = pca_site_sampling
        self.pca: PCA | WeightedSitePCA | None = None
        self.score_mean_: np.ndarray | None = None
        self.score_std_: np.ndarray | None = None

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        # Old cached PCA objects have no subject_normalization attribute.
        mode=getattr(self,'subject_normalization','center')
        if mode=='center': return participant_center(x)
        if mode=='zscore': return participant_zscore(x)
        raise ValueError('Unknown subject normalization in fitted transform')

    def fit(self, records: Sequence[SubjectRecord]) -> "SourceOnlyPCATransform":
        if not records:
            raise ValueError('No source records for PCA')
        if len({r.n_rois for r in records}) != 1:
            raise ValueError('All PCA source records must have the same ROI dimension')
        sites = sorted({r.site for r in records},key=_natural_key)
        mode = getattr(self,'pca_site_sampling','balanced_subsample')
        if mode == 'weighted_all':
            # Stream one scan at a time. Neither labels nor target scans enter
            # these sums; a small source site cannot cap the other sites' TRs.
            p = records[0].n_rois
            counts = {s:0 for s in sites}
            sums = {s:np.zeros(p,dtype=np.float64) for s in sites}
            cross = {s:np.zeros((p,p),dtype=np.float64) for s in sites}
            for r in records:
                x = self._normalize(load_timeseries(r))
                counts[r.site] += len(x)
                sums[r.site] += x.sum(axis=0)
                cross[r.site] += x.T @ x
            self.pca = WeightedSitePCA(self.n_components).fit_site_moments(counts,sums,cross)
            # The fitted PCA is centered under the same weighted measure.
            self.score_mean_ = np.zeros(self.n_components,dtype=np.float64)
            self.score_std_ = np.maximum(np.sqrt(self.pca.explained_variance_),1e-8)
            self.summary_ = dict(pca_site_sampling=mode,
                site_timepoints_available=counts,site_timepoints_used=dict(counts),
                site_weights=self.pca.site_weights_,total_timepoints_used=sum(counts.values()),
                pca_points_per_site_applies=False,
                covariance='population covariance; equal site mass; uniform TR mass within site',
                scaling='sqrt of weighted population eigenvalues; floor 1e-8',
                n_samples_note='Included TR count; temporal observations are not independent samples',
                subject_normalization=getattr(self,'subject_normalization','center'))
            return self
        if mode != 'balanced_subsample':
            raise ValueError('Unknown PCA sampling mode')
        rng = np.random.default_rng(self.seed)
        chunks = []
        site_arrays = []
        for site in sorted({r.site for r in records}, key=_natural_key):
            arr = [self._normalize(load_timeseries(r)) for r in records if r.site == site]
            x = np.concatenate(arr, axis=0)
            site_arrays.append(x)
        n = min(self.max_timepoints_per_site, min(map(len, site_arrays)))
        if n < 2:
            raise ValueError("Insufficient PCA samples")
        for x in site_arrays:
            if n < len(x):
                x = x[rng.choice(len(x), size=n, replace=False)]
            chunks.append(x)
        X = np.concatenate(chunks, axis=0)
        nc = self.n_components
        if nc > min(X.shape[0] - 1, X.shape[1]):
            raise ValueError(f"Requested D={nc} exceeds PCA input {X.shape}")
        if nc < 1:
            raise ValueError("PCA has no valid component")
        self.pca = PCA(n_components=nc, svd_solver="randomized", random_state=self.seed)
        # Use the same saved PCA projection for fitting the score scaler and
        # every later scan. Randomized fit_transform can differ from transform.
        self.pca.fit(X)
        Z = self.pca.transform(X)
        self.score_mean_ = Z.mean(axis=0)
        self.score_std_ = np.maximum(Z.std(axis=0, ddof=0), 1e-8)
        self.summary_ = dict(pca_site_sampling=mode,
            site_timepoints_available={s:len(x) for s,x in zip(sites,site_arrays)},
            site_timepoints_used={s:int(n) for s in sites},
            site_weights={s:1/len(sites) for s in sites},total_timepoints_used=int(len(X)),
            pca_points_per_site_applies=True,
            covariance='sklearn PCA of balanced random subsample',
            scaling='population standard deviation of sampled training PCA scores; floor 1e-8',
            n_samples_note='Included TR count; temporal observations are not independent samples',
            subject_normalization=getattr(self,'subject_normalization','center'))
        return self

    def transform_array(self, x: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("PCA not fitted")
        z = self.pca.transform(self._normalize(x))
        return (z - self.score_mean_) / self.score_std_

    def transform(self, records: Sequence[SubjectRecord]) -> list[np.ndarray]:
        return [self.transform_array(load_timeseries(r)) for r in records]


def make_indices(seqs: Sequence[np.ndarray]) -> np.ndarray:
    lens = np.asarray([len(x) for x in seqs], int)
    starts = np.r_[0, np.cumsum(lens[:-1])]
    return np.c_[starts, starts + lens]


def concat_sequences(seqs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate(seqs, axis=0), make_indices(seqs)


def split_by_indices(x: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(x[int(a):int(b)]) for a, b in indices]


def save_feature_matrix(path: str | Path, records: Sequence[SubjectRecord], X: np.ndarray, feature_names, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=np.asarray(X, np.float32),
        subject_id=np.asarray([r.subject_id for r in records], object),
        site=np.asarray([r.site for r in records], object),
        y=np.asarray([r.label for r in records], int),
        group=np.asarray([r.group for r in records], object),
        feature_names=np.asarray(list(feature_names), object),
        metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
    )
import json
from pathlib import Path
from typing import Sequence
import numpy as np


def write_loso_splits(records: Sequence[SubjectRecord], path: str | Path) -> None:
    rows = []
    for site in sorted({r.site for r in records}):
        rows.append({
            "name": f"site_{site}",
            "train_ids": [r.subject_id for r in records if r.site != site],
            "test_ids": [r.subject_id for r in records if r.site == site],
        })
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"protocol":"LOSO", "folds":rows}, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split_file(path: str | Path, records: Sequence[SubjectRecord]):
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    folds = d["folds"] if isinstance(d, dict) else d
    by_id = {r.subject_id: r for r in records}
    manifest_ids = set(by_id)
    manifest_sites = sorted({r.site for r in records})

    split_ids = set()
    split_test_sites = []
    for f in folds:
        split_ids.update(map(str, f.get("train_ids", [])))
        split_ids.update(map(str, f.get("test_ids", [])))
        name = str(f.get("name") or f.get("fold") or "")
        if name.startswith("site_"):
            split_test_sites.append(name[5:])

    missing = sorted(split_ids - manifest_ids)
    extra = sorted(manifest_ids - split_ids)
    if missing or extra:
        msg = [
            "Manifest/split mismatch detected before model fitting.",
            f"split_file={path}",
            f"manifest_subjects={len(manifest_ids)}, split_subjects={len(split_ids)}",
            f"manifest_sites={manifest_sites}",
            f"split_test_sites={sorted(set(split_test_sites))}",
        ]
        if missing:
            msg.append(f"IDs present in splits but absent from manifest (first 10): {missing[:10]}")
        if extra:
            msg.append(f"IDs present in manifest but absent from splits (first 10): {extra[:10]}")
        msg.append(
            "Most commonly this means $Manifest and $Splits point to different datasets/protocol directories. "
            "Reset both variables from the same $Bench and rerun prepare_benchmark_v3.py if needed."
        )
        raise RuntimeError("\n".join(msg))

    out=[]
    seen_test_ids=set()
    for f in folds:
        name=f.get("name") or f.get("fold")
        train_ids=list(map(str,f["train_ids"]))
        test_ids=list(map(str,f["test_ids"]))
        if set(train_ids) & set(test_ids):
            raise ValueError(f"{name}: train/test subject overlap")
        dup=set(test_ids) & seen_test_ids
        if dup:
            raise ValueError(f"{name}: test subjects already appeared in another LOSO fold: {sorted(dup)[:10]}")
        seen_test_ids.update(test_ids)
        if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
            raise ValueError(f"{name}: duplicate IDs within fold")
        if set(train_ids) | set(test_ids) != manifest_ids:
            raise ValueError(f"{name}: incomplete partition")
        tr=[by_id[x] for x in train_ids]
        te=[by_id[x] for x in test_ids]
        if not tr or not te or len({r.site for r in te}) != 1 or {r.site for r in tr} & {r.site for r in te}:
            raise ValueError(f"{name}: not a strict LOSO split")
        if any(name == old[0] for old in out):
            raise ValueError("Duplicate fold name")
        out.append((name,tr,te))
    if seen_test_ids != manifest_ids:
        raise RuntimeError("LOSO test folds do not cover the manifest exactly once.")
    return d,out


def save_fold_features(outdir, fold, tr_rec, te_rec, Xtr, Xte, names, metadata=None):
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    Xtr=np.asarray(Xtr,float); Xte=np.asarray(Xte,float)
    if Xtr.ndim!=2 or Xte.ndim!=2 or Xtr.shape[1]!=Xte.shape[1]:
        raise ValueError(f"{fold}: feature dimension mismatch {Xtr.shape} vs {Xte.shape}")
    if len(Xtr)!=len(tr_rec) or len(Xte)!=len(te_rec) or Xtr.shape[1]!=len(names):
        raise ValueError("Feature rows/names do not match records")
    if not np.isfinite(Xtr).all() or not np.isfinite(Xte).all():
        raise ValueError(f"{fold}: non-finite features")
    np.savez_compressed(outdir/f"{fold}.npz",
        X_train=Xtr.astype(np.float32), X_test=Xte.astype(np.float32),
        y_train=np.asarray([r.label for r in tr_rec],int), y_test=np.asarray([r.label for r in te_rec],int),
        site_train=np.asarray([r.site for r in tr_rec],object), site_test=np.asarray([r.site for r in te_rec],object),
        id_train=np.asarray([r.subject_id for r in tr_rec],object), id_test=np.asarray([r.subject_id for r in te_rec],object),
        feature_names=np.asarray(list(names),object), metadata_json=json.dumps(metadata or {},ensure_ascii=False))
