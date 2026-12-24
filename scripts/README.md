# scripts/

Production, validation, and figure scripts for the `diffcmb` analysis. The Python package lives in `diffcmb/diffcmb/` and unit tests live in `tests/`.

Run every command from the repository root with the package on `PYTHONPATH`:

```bash
PYTHONPATH=diffcmb .venv/bin/python scripts/<folder>/<script>.py --help
```

| Location | Contents |
|---|---|
| `pipeline/` | Chain driver `coverage_ensemble_chain.py` and real-sky setup (`real_sky_setup.py`, `prepare_real_data.py`). |
| `calibration/` | Ensemble harvesting and simulation-based calibration (SBC): `aggregate_coverage_ranks.py`, `sbc_joint_likelihood.py`, `strict_sbc_ranks.py`, `validate_*.py`, `null_alm_power_rank_flat_prior.py`, `expected_aware_bias_flat_prior.py`, `diagnose_calibration_stationarity.py`, and `rescale_guard.py`. |
| `realdata/` | Real-data chain summaries and comparisons (`realdata_summary.py`, `realdata_compare.py`). |
| `npe/` | Neural posterior estimation (NPE) benchmark (`npe_*.py`). |
| `br_lcdm.py` | Factorised Blackwell–Rao likelihood for cosmological parameters from saved chains. |
| `_paths.py` | Cross-folder import helper. A script puts `scripts/` on `sys.path` and runs `import _paths`, which adds `diffcmb/`, `scripts/`, and every active Python subfolder (`calibration/`, `diagnostics/`, `npe/`, `paper/`, `pipeline/`, `realdata/`), skipping `archive/` and `slurm/`. |
| `paper/` | Paper figure scripts, `paper_style.py`, lossless PDF cropper `crop_like_committed.sh`, and helper module `plot_joint_cl_clpp_posterior.py`. `make figures` runs the core ensemble scripts (`fig_maps.py`, `fig_convergence.py`, `fig1_validation.py`, `fig_joint_coupling.py`, `fig2_bias_reduction.py`, `fig3_uncertainty_propagation.py`). Separate `Makefile` targets run the remaining figure scripts: `make figure-npe` (`fig_npe.py`), `make figure-realdata` (`fig_realdata.py`), and `make figure-lcdm` (`fig_lcdm.py`). `fig_schematic.py` and `fig4_joint_posterior.py` are run standalone. |
| `diagnostics/` | One-off checks from the exact-operator analysis (band-edge, dense reference, real-sky versus full-sky comparison, mask edge, and review checks). Results are recorded in `achievements.md`. |
| `slurm/` | SLURM batch scheduler wrappers for the current scripts. Submit them from the repository root, for example `sbatch scripts/slurm/submit_ensemble_exact_lmax64.slurm`. |
| `archive/` | Superseded scripts from the legacy bilinear lensing operator: legacy samplers and pilots, `debug_*`, `gate_*`, `smoke_*`, benchmarks, and messenger/MCLMC studies. `archive/slurm/` holds their wrappers. Kept for the record and not maintained. |

## Tests

```bash
make test
# or:
PYTHONPATH=diffcmb .venv/bin/python -m pytest -q
```

`tests/conftest.py` imports `scripts/_paths.py`, putting `diffcmb/`, `scripts/`, and every active script subfolder on `sys.path` so tests can import any script by bare module name. Tests marked `slow` are deselected by default in `pyproject.toml` (run them with `-m slow`). Tests marked `needs_cosma_data` are skipped when `results/analysis/` is absent.
