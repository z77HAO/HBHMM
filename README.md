# HBHMM: Hierarchical Bayesian Hidden Markov Modeling for Cross-Site Major Depressive Disorder Identification

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

Official PyTorch/Pyro implementation of **"Hierarchical Bayesian Hidden Markov Modeling for Cross-Site Major Depressive Disorder Identification"** (*IEEE Transactions on Neural Systems and Rehabilitation Engineering*).

---

## Overview

Scanner hardware and acquisition-protocol differences across hospitals challenge conventional single-level hidden Markov models (HMMs) in multisite resting-state fMRI (rs-fMRI): complete pooling conflates shared brain states with site shifts, whereas separate per-site fitting produces noisy, unaligned states that cannot transfer directly to unseen hospitals.

**HBHMM** provides a unified hierarchical probabilistic and geometric framework for cross-site brain-state modeling and major depressive disorder (MDD) identification:
- **Hierarchical Partial Pooling**: Anchors site-specific transition logits and regional emission means to a shared population brain-state template $\Theta _ 0$ ($\boldsymbol{\pi} _ 0$, $\mathbf{A} _ 0$, $\boldsymbol{\mu} _ 0$, and $\boldsymbol{\sigma}$) via non-centered Gaussian random effects and state-dependent exponential shrinkage priors ($\tau _ {A,k}$ and $\tau _ {\mu,k}$).
- **Exact State Marginalization & Variational Inference**: Marginalizes out discrete latent state sequences exactly via the log-domain forward algorithm during stochastic variational inference.
- **Zero-Offset Shared-Reference Decoding**: Evaluates posterior state responsibilities $\boldsymbol{\Gamma} _ i$ directly under $\Theta _ 0$ ($\mathbf{u} = \mathbf{0}$), maintaining consistent state correspondence across training and unseen sites without retraining.
- **State-Conditioned Riemannian Representation**: Maps aligned state posteriors back onto 90-ROI anatomical BOLD sequences with Kish effective-sample-size moment shrinkage and site-balanced Riemannian tangent-space projection for cross-site diagnosis.

---

## Repository Structure

```text
HBHMM_GitHub_Release/
├── hbhmm/
│   ├── __init__.py               # Public package API
│   ├── core.py                   # Hierarchical Bayesian HMM, exact forward-backward, Viterbi, Pyro SVI
│   ├── data.py                   # Multisite ROI loader, within-scan normalization, site-balanced PCA
│   ├── fast_decode.py            # Posterior-averaged zero-offset shared-reference decoding (Theta_0)
│   ├── riemannian.py             # Effective-sample moment shrinkage & Riemannian tangent classification
│   ├── features.py               # Temporal state dynamics summaries (occupancy, dwell, switching, entropy)
│   └── classification.py         # Leave-one-site-out (LOSO) evaluation utilities
├── scripts/
│   ├── quickstart_demo.py        # Self-contained synthetic multisite demo (no external data required)
│   ├── train_eval_loso.py        # Cross-site LOSO MDD classification, sample budgets, and ablations
│   ├── extract_brain_states.py   # Unsupervised full-cohort brain-state & AAL90 network characterization
│   └── run_synthetic_recovery.py # Synthetic multisite Gaussian HMM parameter recovery benchmark
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Datasets & Citations

No clinical neuroimaging data are distributed in this repository. Experiments in the paper use de-identified regional BOLD time series from the **90 cerebral regions of the AAL90 atlas** across two public multisite rs-fMRI cohorts:

1. **REST-meta-MDD Consortium** (7 sites, $N = 1222$): [http://rfmri.org/REST-meta-MDD](http://rfmri.org/REST-meta-MDD)
2. **SRPBS Multi-disorder MRI Dataset** (6 sites, $N = 853$): [https://bicr-resource.atr.jp/srpbsopen/](https://bicr-resource.atr.jp/srpbsopen/)

### Input Format

Store each participant's AAL90 ROI sequence as a finite 2-D `.npy` array of shape `(T_i, 90)`:

```text
<DATA_ROOT>/
├── REST-meta-MDD/
│   └── rest_meta_fmri_S<SiteID>/{HC,MDD}/*.npy
└── SRPBS/
    └── <SiteCode>/{HC,MDD}/*.npy
```

### Dataset & Atlas References

Please cite the original dataset and atlas publications when using these resources:

- **REST-meta-MDD**: C.-G. Yan *et al.*, "Reduced default mode network functional connectivity in patients with recurrent major depressive disorder," *Proc. Natl. Acad. Sci. USA*, vol. 116, no. 18, pp. 9078–9083, 2019, doi: `10.1073/pnas.1900390116`.
- **SRPBS**: S. C. Tanaka *et al.*, "A multi-site, multi-disorder resting-state magnetic resonance image database," *Sci. Data*, vol. 8, no. 1, Art. no. 227, 2021, doi: `10.1038/s41597-021-01004-8`.
- **AAL90 Atlas**: N. Tzourio-Mazoyer *et al.*, "Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain," *NeuroImage*, vol. 15, no. 1, pp. 273–289, 2002, doi: `10.1006/nimg.2001.0978`.
- **DPARSF**: C.-G. Yan and Y.-F. Zang, "DPARSF: A MATLAB toolbox for 'pipeline' data analysis of resting-state fMRI," *Front. Syst. Neurosci.*, vol. 4, Art. no. 13, 2010, doi: `10.3389/fnsys.2010.00013`.

---

## Installation

```bash
conda create -n hbhmm python=3.11 -y
conda activate hbhmm
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Usage

### 1. Quickstart Demo (No External Data Needed)

Run an end-to-end synthetic 4-site 90-ROI check (site-balanced PCA $\to$ HBHMM variational inference $\to$ shared-reference decoding $\to$ Riemannian tangent classification on a held-out site):

```bash
python scripts/quickstart_demo.py --steps 250 --draws 32 --device cpu
```

### 2. Cross-Site LOSO MDD Classification & Controlled Ablations

```bash
# Full-source LOSO cross-site classification with HBHMM
python scripts/train_eval_loso.py \
  --dataset rest \
  --data-root /path/to/DATA_ROOT/REST-meta-MDD \
  --out-dir outputs/rest_full_loso \
  --mode hbhmm

# Limited source-site sample budget (e.g., n = 16 balanced participants per source site)
python scripts/train_eval_loso.py \
  --dataset srpbs \
  --data-root /path/to/DATA_ROOT/SRPBS \
  --out-dir outputs/srpbs_n16 \
  --per-site-budget 16 \
  --mode hbhmm

# Controlled component ablations (`shared_hmm` or `global_roi`, or `--tau-weighting`)
python scripts/train_eval_loso.py \
  --dataset rest \
  --data-root /path/to/DATA_ROOT/REST-meta-MDD \
  --out-dir outputs/rest_ablation_shared \
  --mode shared_hmm \
  --propensity-balance
```

### 3. Unsupervised Multi-Scanner Brain-State Characterization

```bash
python scripts/extract_brain_states.py \
  --dataset rest \
  --data-root /path/to/DATA_ROOT/REST-meta-MDD \
  --out-dir outputs/rest_brain_states
```

### 4. Synthetic Multisite Parameter Recovery Benchmark

```bash
python scripts/run_synthetic_recovery.py \
  --replicates 5 \
  --out-csv outputs/synthetic_recovery.csv
```

---

## Citation

```bibtex
@article{zhao2026hbhmm,
  author  = {Zhao, Qiqi and Liang, Feng and Zeng, Runhao and Wang, Wei and Hu, Xiping},
  title   = {Hierarchical {Bayesian} Hidden {Markov} Modeling for Cross-Site Major Depressive Disorder Identification},
  journal = {IEEE Trans. Neural Syst. Rehabil. Eng.},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
