# AGENTS.md

Guidance for coding agents working in `diffcmb`, a differentiable, curved-sky, joint Bayesian cosmic microwave background (CMB) lensing package.

## Project documents

Read these before planning nontrivial work. All of these Markdown notes are local untracked files on disk (gitignored by `*.md`), except `README.md`, `scripts/README.md`, `AGENTS.md`, and `docs/paper/main.tex`. Do not duplicate content across them:

- `ROADMAP.md`: forward-looking task list, live job status, open user decisions, and standing rules. Check here first for what comes next.
- `achievements.md`: condensed record of validated results, closed sampler routes (and why they failed, so they are not retried without new evidence), bugs caught by validation, and claim limits.
- `literature.md`: annotated bibliography and positioning argument. Its standing rule requires re-scanning the arXiv preprint archive for both curved-sky samplers / Marginal Unbiased Score Expansion (MUSE) and generative or diffusion lensing methods before every submission milestone.
- `docs/notes/`: longer design notes: `cmblensing_benchmark_notes.md` (benchmark design written up in `docs/paper/main.tex`, section `sec:cmblensing`), `restore_missing_alm_dof_scoping.md` (record of packing-dependent sites; read before touching the packing), and `t1_1_learned_posterior_scoping.md` (design note for the neural posterior benchmark). The active manuscript repository is the sibling directory `papers/7_DiffCMB`.
- `docs/dashboard.md`: live status of production chains, headline calibration numbers, and how to read spectrum rows. Also reachable via the cluster symlink `results/analysis/dashboard.md`. Check before harvesting or citing any chain.

When asked to continue the roadmap, read the next open item in `ROADMAP.md` and the relevant sections of `achievements.md`.

## Cluster storage rule

`results/analysis` is a symlink into `/cosma5`. The `dine2` partition does not mount `/cosma5`, so never run a job that reads or writes `results/analysis` on `dine2`.

## Commands

```bash
# Run all fast tests (always use make or .venv/bin/python; system Python lacks
# TensorFlow and healpy and causes skipped tests and ImportError failures)
make test
# or
PYTHONPATH=diffcmb .venv/bin/python -m pytest -q

# Run a single test file
PYTHONPATH=diffcmb .venv/bin/python -m pytest tests/test_alm.py

# Lint with ruff
make precommit
# or directly:
.venv/bin/ruff check diffcmb/ tests/ --fix

# Set up virtual environment with all dependencies
make setup

# Build the optional Rust spherical-harmonic extension
make build-rust

# Build paper figures (core ensemble, NPE, real data, Blackwell-Rao)
make figures
make figure-npe
make figure-realdata
make figure-lcdm
```

## Architecture

The package lives in `diffcmb/diffcmb/` and runs a pipeline from cosmological parameters via the Code for Anisotropies in the Microwave Background (CAMB) to Markov chain Monte Carlo (MCMC) samples, culminating in a four-block Gibbs sampler over unlensed harmonic coefficients (`alm`), CMB power spectrum ($C_\ell$), lensing potential ($\phi$), and lensing power spectrum ($C_L^{\phi\phi}$):

```
CAMB params -> power.py -> alm_utils.py -> model.py -+- samplers.py (C_l|alm exact, alm|C_l,phi HMC)
                                                     +- lensing.py + sht_ducc.py (phi|alm,C_l HMC,
                                                                                  C_L^phiphi|phi exact)
```

`diffcmb/rust_sph/` contains an optional Rust extension that parallelises dense spherical harmonic matrix construction with Rayon. For large multipole cutoffs (`lmax >= 300`), dense matrices do not scale and are superseded by the matrix-free `ducc0` spherical harmonic transform (SHT) path (`use_matrixfree_sht=True`).

### Module responsibilities

- `power.py`: CAMB spectra and transfer functions. Production uses `fiducial_spectra(lmax)` for raw unlensed $C_\ell^{TT}$ and $C_L^{\phi\phi}$ at `LCDM_PARAMS` (physical densities $\omega_b = 0.0223$, $\omega_c = 0.1188$). `beam_pixwin_transfer` and `beam_pixwin_transfer_packed` compute the Gaussian beam times Hierarchical Equal Area isoLatitude Pixelation (HEALPix) pixel window. Legacy `call_CAMB_map` and `LCDM_PARAMS_LEGACY` (`[67.74, 0.0486, 0.2589, 0.06, 0.0, 0.066]`) pass $\Omega$ as $\omega$, omit a $2\pi$ factor, and return lensed total TT; keep them only for reproducing legacy chains (replays read spectra from the saved chain file, never from CAMB).
- `alm.py`: minimal utilities for adding Gaussian pixel noise (`noisemapfunc`) and evaluating a single spherical harmonic at one pixel (`sphharm`).
- `alm_utils.py`: harmonic and map transforms. Two harmonic index orderings exist: author ordering (`mo`, row-major by `(L, m)`, used inside `model.py::_psi_tf_raw` / `psi_tf` and `lensing.py::psi_lensed`) and HEALPix ordering (`ho`, column-major by `m`, used by all `hp.*` functions). `almmotho` converts `mo` to `ho`; `almhotmo` converts `ho` to `mo`. Functions prefixed with `hp` expect HEALPix ordering; bare names expect author ordering. TensorFlow (TF) variants (`splittosingularalm_tf`, `almtomap_tf`) operate on TF tensors. `packed_sizes(lmax)` and `packed_length(lmax)` are the single definition of the packed vector's `(n_real, n_imag)` split; derive all lengths from them rather than hardcoding formulas. `packed_dof_per_multipole(lmax)` returns the number of real degrees of freedom (dof) per multipole ($2L + 1$ for $L \ge 2$), and `invgamma_shape_for_spectrum(lmax, a0)` returns the resulting inverse-Gamma shape for Blocks 1 and 4.
- `tf_helpers.py`: legacy helper `multtensor(_lmax, _lenalm)` building a `(lmax, len_alm)` weight tensor of `1.0` and `2.0`. Nothing in `diffcmb/`, `scripts/`, or `tests/` calls it (`model.py` uses `self.l_weights` instead).
- `sht_ducc.py`: matrix-free SHTs via `ducc0`, wrapped in `tf.custom_gradient` and `tf.py_function` (about 500x faster than dense matrices). `HealpixSHT` caches ring geometry and implements both full-sky (`synthesis_full`) and masked-sky (`masked_synthesis`) transforms and their adjoints, controlled by `nthreads`. `masked_synthesis_tf` and `full_synthesis_tf` expose them to TF; bilinear lensing uses full-sky synthesis because deflected positions can fall outside the mask.
- `lensing.py`: differentiable curved-sky weak-lensing operator, selected by `model.lensing_operator`. `'exact'` (production default in scripts) uses `lens_alm_exact_tf` to evaluate band-limited harmonic coefficients at geodesically deflected points via `ducc0` `synthesis_general` with physical sign $T(\hat n + \nabla\phi)$ (`DEFLECTION_SIGN_PHYSICAL = +1.0`). `'bilinear'` (legacy default on `CosmologyAdvancedSampling`) interpolates the pixel map with `hp.get_interp_weights` using `DEFLECTION_SIGN_LEGACY = -1.0`. `apply_lensing_tf` interpolates a full-sky pixel map via precomputed weights, and `lens_map_phi_diff_tf` differentiates bilinear pixel lensing with respect to $\phi$. `lens_map_tf` deflects an unlensed packed harmonic vector through fixed $\phi$, and `psi_lensed` computes the lensed negative log-posterior used by Block 2 and (via `log_prob_phi_block`) Block 3. Under `'exact'`, both call `lens_alm_exact_tf` directly on harmonic coefficients; under `'bilinear'`, both branch on `model.use_matrixfree_sht` (`sht_ducc.py::full_synthesis_tf` vs dense `model.sph_parts`). Also holds `estimate_phi_diag_fisher` and `estimate_phi_block_hessian` (closed preconditioner routes), `compute_sl_phi_np` and `sample_cl_phiphi_given_phi` (Block 4 inverse-Gamma draw with optional proper conjugate prior `prior_nu`/`cl_phiphi_fid`), and the ancillary rescale moves `sample_phi_amplitude_rescale` and `sample_phi_band_rescale`. Both full-sky and masked-sky matrix-free paths are validated. At nonzero φ the dense path is not a valid masked-sky reference, so that case is checked by finite differences on the matrix-free path itself (`tests/test_sht_ducc.py`).
- `model.py`: `CosmologyAdvancedSampling` runs model setup and builds the initial parameter vector `x0`. Its constructor accepts `use_matrixfree_sht=False`, `sht_nthreads=0`, `lensing_operator='bilinear'` (or `'exact'`, which requires `use_matrixfree_sht=True`), `beam_fwhm_arcmin=None` (diagonal Gaussian beam times HEALPix pixel window via `power.py::beam_pixwin_transfer`), and `noise_map=None` (per-pixel noise standard deviation giving `self.Ninv = 1 / noise_map**2`). `_ensure_tf_tensors()` lazily creates TF tensors (`self.alm_weights`, `self.l_indices`, `self.l_weights`, `self.imag_indices`, `self.beam_pixwin_per_l`, and either `self._sht` or `self.sph_parts`/`self.sph`; `self.shape` remains `None`). `psi_tf` is the unlensed negative log-posterior. `compute_sl_np` computes $S_\ell = \sum_m |a_{\ell m}|^2$ with packed real and imaginary weights, and `sample_cl_given_alm` draws Block 1 from $\mathrm{InvGamma}(k_\ell/2 + a_0, b_0 + S_\ell/2)$ via `invgamma_shape_for_spectrum` (flat prior $a_0 = -1, b_0 = 0$ by default, or proper conjugate prior via `prior_nu` and `cl_fid`).
- `samplers.py`: `find_map_estimate` (maximum a posteriori, MAP, optimiser), `run_chain_hmc` and `run_chain_nut` (TensorFlow Probability, TFP, wrappers for Hamiltonian Monte Carlo, HMC, and the No-U-Turn Sampler, NUTS), and the production four-block Gibbs driver `run_gibbs_chain`. Block 1 ($C_\ell \mid a_{\ell m}$) is an exact inverse-Gamma draw with optional `cl_prior_nu` and `cl_prior_fid`. Block 2 ($a_{\ell m} \mid C_\ell, \phi$) uses HMC (`alm_sampler='hmc'`; conjugate gradient `'cg'` and `'messenger'` also exist, but `'cg'` is biased when $\phi$ is active and `'messenger'` is disallowed with $\phi$). Block 3 ($\phi \mid a_{\ell m}, C_\ell$), enabled by `cl_phiphi_full`, uses HMC (`phi_n_lfs` controls mixing; requires `alm_sampler` in `('hmc', 'cg')`). Block 4 ($C_L^{\phi\phi} \mid \phi$), enabled by `sample_cl_phiphi=True`, resamples the lensing power spectrum every sweep, rebuilds the $\phi$ mass matrix, appends `cl_phiphi_samples` to the return tuple, and is mutually exclusive with `phi_mass_matrix='fisher'`. `cl_phiphi_prior_nu` sets a proper conjugate prior and snapshots the fiducial spectrum before the sweep loop so the prior centre stays fixed. `seed` seeds both NumPy and TF global streams. `checkpoint_path` and `checkpoint_every` save and resume `alm`, `lncl`, `phi`, and `cl_phiphi` state. Also supports `phi_rescale_move`, `phi_fixed`, and `alm_fixed`.
- `qe.py`: curved-sky temperature quadratic-estimator (QE) lensing noise $N_L^{\phi\phi}$, used as an external width yardstick.
- `load_results.py`: `load_cmb_chains`, exported from `diffcmb/__init__.py`.
- `mclmc.py` and `messenger.py`: microcanonical Langevin Monte Carlo (MCLMC) and messenger-field modules kept in the package (closed for production; see `achievements.md`).

### Dependency guards

All heavy dependencies (`healpy`, `scipy`, `tensorflow`, `tensorflow_probability`, `camb`, and `ducc0`) are imported inside `try/except` blocks at module level and set to `None` on failure. Functions needing them raise `ImportError` at call time so the package stays importable in minimal environments.

### Parameter vector layout (`x0` / `_params`)

The sampled parameter vector encodes three contiguous blocks:

1. `_lncl[2 : lmax]`: log power spectrum coefficients (length `lmax - 2`).
2. `_realalm`: real parts of harmonic coefficients for $L \ge 2$, $m \ge 0$ (excluding monopole and dipole).
3. `_imagalm`: imaginary parts for $L \ge 2$, $m \ge 1$.

Key invariants:

- This layout carries all $k_L = 2L + 1$ real degrees of freedom per multipole ($L \ge 2$). `alm_utils.py::splittosingularalm` sets the imaginary part to zero only when `m == 0`, as required for a real scalar field on the sphere.
- The Gaussian prior normalisation is $C_L^{-k_L/2}$ with $k_L = 2L + 1$. Against an inverse-Gamma prior $\mathrm{InvGamma}(a_0, b_0)$, the exact conditional is $\mathrm{InvGamma}(k_L/2 + a_0,\; b_0 + S_L/2)$. Under the default flat prior ($a_0 = -1, b_0 = 0$) this gives $\mathrm{InvGamma}(L - 0.5,\; S_L/2)$; under a proper conjugate prior with strength $\nu$ ($a_0 = \nu/2, b_0 = \nu C_L^{\mathrm{fid}}/2$) it gives $\mathrm{InvGamma}(L + 0.5 + \nu/2,\; (S_L + \nu C_L^{\mathrm{fid}})/2)$. Always call `invgamma_shape_for_spectrum` rather than hardcoding a formula.
- Checkpoints are versioned with `samplers.PACKING_VERSION` (currently `2`). `run_gibbs_chain` writes this version into every checkpoint and refuses to resume any file whose version or vector length does not match. Bump `PACKING_VERSION` if the layout ever changes.
- See `docs/notes/restore_missing_alm_dof_scoping.md` for the full list of packing-dependent call sites before modifying the layout.
- Current certified exact-operator ensembles live at `results/analysis/ens_exact_l64_A3000_n30_nu30_strict` (strict simulation-based calibration, SBC, proper $\nu = 30$ priors on both spectra), `results/analysis/ens_exact_l64_A3000_n30_nu30_long` (science ensemble, flat $C_\ell^{TT}$ prior, $\nu_\phi = 30$), and `results/analysis/ens_exact_l64_A3000_n30_nocl4` (Block 4 off). See `achievements.md` and `docs/dashboard.md` for headline numbers.

### `tests/` vs `scripts/`

See `scripts/README.md` for the full folder layout. Active scripts are split into `scripts/pipeline/`, `scripts/calibration/`, `scripts/realdata/`, `scripts/npe/`, `scripts/paper/`, `scripts/diagnostics/`, `scripts/slurm/`, and top-level `scripts/br_lcdm.py`, with superseded legacy scripts in `scripts/archive/` (and `scripts/archive/slurm/`). Scripts import across active folders by bare module name by putting `scripts/` on `sys.path` and running `import _paths` (`scripts/_paths.py` adds `diffcmb/`, `scripts/`, and every active Python subfolder). `tests/conftest.py` imports `scripts/_paths.py` for the same paths. `pyproject.toml` defines two pytest markers: `slow` (deselected by default) and `needs_cosma_data` (skipped when `results/analysis/` is absent). Talk figure scripts go in the gitignored top-level `talks/`, never in `scripts/`.

- Unit tests in `tests/` (`test_lensing.py`, `test_lensing_exact.py`, `test_samplers.py`, `test_sht_ducc.py`, and others) give fast, deterministic coverage at small `lmax`. Run them for any code change.
- Pipeline and figure tests cover the scripts at toy size: `test_scripts_pipeline.py` runs `coverage_ensemble_chain.py` (aware and blind), chain replay, `fig2_bias_reduction.py`, `fig3_uncertainty_propagation.py`, `fig_maps.py`, and calibration helpers. `test_paper_figures.py` covers `paper_style`, `fig_maps`, `fig_convergence`, `fig1_validation`, `fig3_uncertainty_propagation`, `fig4_joint_posterior`, `fig_schematic`, `fig_npe`, and `fig_lcdm`. `test_fig_joint_coupling.py` covers `fig_joint_coupling.py`, and `test_realdata_summary.py` covers `fig_realdata.py`.
- `scripts/paper/fig_joint_coupling.py` (called by `make figures`) builds the paper's joint-coupling figure comparing reference and neural posterior estimation (NPE) correlations from saved products. `scripts/paper/plot_joint_cl_clpp_posterior.py` remains in `scripts/paper/` as helper code imported by `fig4_joint_posterior.py`. It standardises each chain before pooling, bootstraps over chains rather than sweeps, and scores the correlation against a within-chain permutation null, because at realistic effective sample sizes the estimator's own noise is as large as the effect.
- `scripts/calibration/validate_coverage_rank_nulls.py` calibrates coverage-ensemble rank statistics against an exact sampler. Run it before reading any spectrum-row flag from `aggregate_coverage_ranks.py` as bias, because interval coverage ranks the truth against its conditional mode and is non-uniform by construction. It also runs two strict checks: `block4_exactness` (a probability integral transform, PIT, of Block 4 with misalignment controls via `--control_lags`, default `1,10,50`, refusing to pass unless at least one lagged control is rejected because lag-1 alone passes when $\phi$ mixes slowly) and `strict_clpp_sbc` (rank of `cl_phiphi_true` among Block 4 samples, defined only when `--cl_phiphi_prior_nu` is set). Both `validate_coverage_rank_nulls.py` and `aggregate_coverage_ranks.py` re-implement the spectrum conditionals and must always read the degrees of freedom and prior from the saved chain (`invgamma_shape_for_spectrum` / `packed_dof_per_multipole`) rather than hardcoding them.
- `scripts/calibration/diagnose_calibration_stationarity.py` separates thinning, burn-in, and sampler defects via thinned field ranks, quarter rank means, and across-chain drift (tested in `tests/test_diagnose_stationarity.py`).
- `scripts/calibration/null_alm_power_rank_flat_prior.py` computes the exact-sampler null for $a_{\ell m}$ power ranks under a flat Block 1 prior by sampling the diagonal full-sky model with both nominal and chain-calibrated effective noise (tested in `tests/test_null_alm_power_rank.py`). Read flat-prior $a_{\ell m}$ field-rank rows against this null rather than uniform.
- `scripts/calibration/rescale_guard.py` refuses rescaled chains lacking `phi_rescale_move_version = 2`.
- `scripts/slurm/*.slurm` are SLURM batch scheduler wrappers submitted from the repository root (`sbatch scripts/slurm/<name>.slurm`). They use `-A durham`, `/cosma5`-mounting central processing unit (CPU) partitions (`cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska` and variants), job-private `$TMPDIR`, and `PYTHONPATH` including `diffcmb/`. Two older wrappers, `submit_diagnose_calibration_exact.slurm` and `submit_harvest_exact_lmax64.slurm`, still request `-p dine2` alone, which can't see `/cosma5`; re-point them before reuse. Archived wrappers in `scripts/archive/slurm/` and scripts in `scripts/archive/` (`gate_*`, `debug_*`, `smoke_*`) are kept for the record only; mirror an existing script's structure when adding a new production validation.
