# diffcmb

[![Python Tests](https://github.com/OscarHickman/diffcmb/actions/workflows/test.yml/badge.svg)](https://github.com/OscarHickman/diffcmb/actions/workflows/test.yml)

`diffcmb` is a Python package for differentiable, curved-sky Bayesian analysis of the cosmic microwave background (CMB) on Hierarchical Equal Area isoLatitude Pixelation (HEALPix) maps. It samples the joint posterior over four quantities: the unlensed CMB temperature harmonic coefficients ($a_{\ell m}$), the CMB angular power spectrum ($C_\ell$), the gravitational lensing potential field ($\phi$), and the lensing potential power spectrum ($C_L^{\phi\phi}$).

## Method Overview

The package uses a four-block Gibbs sampler:

1. $C_\ell \mid a_{\ell m}$: exact inverse-Gamma draw per multipole $\ell$.
2. $a_{\ell m} \mid C_\ell, \phi$: Hamiltonian Monte Carlo (HMC) sampling using matrix-free spherical harmonic transforms (SHTs) via `ducc0`.
3. $\phi \mid a_{\ell m}, C_\ell$: HMC sampling through a differentiable curved-sky geodesic forward lensing operator.
4. $C_L^{\phi\phi} \mid \phi$: exact inverse-Gamma draw for the lensing power spectrum.

Both spectrum blocks draw from $\mathrm{InvGamma}(k_L/2 + a_0,\; b_0 + S_L/2)$. Here $k_L$ is the number of real degrees of freedom (dof) that the packed parameter vector carries at multipole $L$, $S_L$ is the summed harmonic power at multipole $L$, and $(a_0, b_0)$ are the prior shape and scale. The code derives $k_L$ directly from the packed layout rather than assuming a formula; see "Parameter vector layout" in `AGENTS.md`.

The packed vector carries all $k_L = 2L + 1$ real degrees of freedom per multipole for $L \ge 2$, with only the $m = 0$ mode forced real.

By default both spectrum blocks use an improper flat prior ($a_0 = -1$, $b_0 = 0$). For $C_L^{\phi\phi}$, integrating out the flat prior leaves a $\phi$ marginal that rises with amplitude, so the lensing likelihood alone constrains $\phi$. Pass `cl_phiphi_prior_nu` (and `cl_prior_nu` for $C_\ell^{TT}$) to use a proper conjugate inverse-Gamma prior, which is required for strict simulation-based calibration (SBC).

## Validation Status

Strict SBC is evaluated on the band-limited model using the exact geodesic lensing operator (`lensing_operator='exact'`) at $\ell_{\max} = N_{\mathrm{side}} = 64$. The test uses amplified lensing ($A_\phi = 3000$) and uniform pixel noise ($\sigma = 30\,\mu\text{K}$). The calibration ensemble comprises 48 independent skies with proper conjugate priors ($\nu = 30$) on both spectra (`results/analysis/ens_exact_l64_A3000_n30_nu30_strict`), thinned by 50 to 72 draws per chain:

- Three of the four blocks pass: $C_\ell^{TT}$ gives $p_{\mathrm{bin}} = 1.00$, and $a_{\ell m}$ gives $p_{\mathrm{bin}} = 0.178$.
- The lensing spectrum $C_L^{\phi\phi}$ also passes, with $p_{\mathrm{bin}} = 0.185$.
- The lensing potential field $\phi$ fails in the $[30, 60)$ multipole bin, with $p_{\mathrm{bin}} = 0.014$. In that bin the mean normalised rank is $\bar u = 0.626$ and the rank spread is $s_u = 0.225$.
- Holding $a_{\ell m}$ fixed at the truth restores calibration for both $\phi$ ($p_{\mathrm{bin}} = 0.561$) and $C_L^{\phi\phi}$ ($p_{\mathrm{bin}} = 0.128$). This isolates the failure to slow $a_{\ell m}$ and $\phi$ coupling under centred Gibbs alternation rather than a defect in Blocks 3 or 4.
- Joint-likelihood SBC passes with mean normalised rank $\bar u = 0.528$ and Kolmogorov–Smirnov $p = 0.19$.

Under a flat prior, the interval-coverage rank statistic used for spectrum rows is non-uniform even for an exact sampler because it ranks the truth against its conditional mode. Read those rows against the calibrated null from `scripts/calibration/validate_coverage_rank_nulls.py`, not against 0.5. Detailed chain tables live in `docs/dashboard.md` (local file on disk).

## Installation

```bash
# Create virtual environment and install dependencies
make setup

# Optional: build the Rust spherical-harmonic extension for dense SHT acceleration
make build-rust
```

## Quick Start

```python
from diffcmb import CosmologyAdvancedSampling, run_gibbs_chain

# Initialize model
model = CosmologyAdvancedSampling(_lmax=30, _NSIDE=16, _noisesig=1.0, data_mode='synthetic')

# Run joint Gibbs sampling over (alm, C_l) -- Blocks 1-2 only (no phi block)
samples, logp, accepts, final_step_size = run_gibbs_chain(
    model,
    n_samples=500,
    alm_sampler='hmc',
    hmc_step_size=0.01,
    n_lfs=10,
)
# `samples` has shape (n_samples, len(model.x0)): each row packs [ln C_l, real alm, imag alm]
# following the parameter vector layout described in the module docstrings and AGENTS.md.
```

## Running Tests

```bash
make test
# or directly with the virtual environment Python:
PYTHONPATH=diffcmb .venv/bin/python -m pytest -q
```
