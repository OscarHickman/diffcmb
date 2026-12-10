"""review_phi_bin_checks.py (cold review A1 a, A4) on synthetic chains with known answers."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "diagnostics"))
import review_chain_checks as rcc  # noqa: E402
import review_phi_bin_checks as rpb  # noqa: E402

LMAX = 12
N_DRAW = 300


def _write_ensemble(outdir, n_sky, width=1.0, shared_amp=0.0, seed=0, resid_scale=1.0):
    """Exact Gaussian posteriors per coordinate: prior var C v, data = truth + noise of the same
    variance, so the posterior is N(0.5 data, 0.5 C v). `width` scales the draws about the
    posterior mean (width > 1: too wide), `shared_amp` multiplies every draw by one common
    log-normal factor (a shared amplitude), and `resid_scale` scales (mean - truth)."""
    rng = np.random.default_rng(seed)
    L, m, _ = rcc.packed_lm(LMAX)
    v = np.where(m == 0, 1.0, 0.5)
    cl_fid = np.r_[0.0, 0.0, 1.0 / np.arange(2, LMAX) ** 2]
    s = np.sqrt(0.5 * cl_fid[L] * v)  # posterior sd per coordinate
    os.makedirs(outdir, exist_ok=True)
    for r in range(n_sky):
        truth = np.sqrt(cl_fid[L] * v) * rng.standard_normal(L.size)
        data = truth + np.sqrt(cl_fid[L] * v) * rng.standard_normal(L.size)
        mu = truth + resid_scale * (0.5 * data - truth)
        draws = mu + width * s * rng.standard_normal((N_DRAW, L.size))
        draws *= np.exp(shared_amp * rng.standard_normal((N_DRAW, 1)))
        alm_true = rng.standard_normal(L.size)
        alm = alm_true + rng.standard_normal((N_DRAW, L.size))
        lncl = np.log(np.ones(LMAX - 2)) + 0.1 * rng.standard_normal((N_DRAW, LMAX - 2))
        np.savez(os.path.join(outdir, f"chain_r{r:03d}.npz"), lmax=LMAX, realization=r,
                 phi_samples=draws, phi_true_packed=truth, alm_samples=np.hstack([lncl, alm]),
                 alm_true_packed=alm_true, cl_true=np.ones(LMAX + 1), cl_phiphi_fid=cl_fid)
    return cl_fid


def _a1(outdir, **kw):
    _write_ensemble(outdir, 60, **kw)
    _, stats, _, _ = rpb.collect(str(outdir), 2, LMAX)
    return np.array(list(stats.values()))


def test_calibrated_posterior_gives_unit_z_and_no_shared_amplitude(tmp_path):
    a = _a1(tmp_path)
    assert abs(a[:, 0].mean() - 0.5) < 0.1
    assert 0.75 < a[:, 1].std(ddof=1) < 1.3
    assert 0.8 < np.median(a[:, 2]) < 1.2
    assert np.median(a[:, 5]) > 0.6 * N_DRAW  # independent draws


def test_too_wide_posterior_narrows_z_spread(tmp_path):
    # mutation check of the spread statistic: draws 1.6x too wide
    a = _a1(tmp_path, width=1.6)
    assert a[:, 1].std(ddof=1) < 0.75


def test_shared_amplitude_raises_R(tmp_path):
    a = _a1(tmp_path, shared_amp=0.3)
    assert np.median(a[:, 2]) > 3.0


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_scatter_ratio_recovers_the_residual_scale(tmp_path, scale):
    cl_fid = _write_ensemble(tmp_path, 200, resid_scale=scale)
    lmax, _, resid, fid = rpb.collect(str(tmp_path), 2, LMAX)
    # N_L = C_L makes QE+prior scatter sqrt(C_L/2), the synthetic posterior sd
    nl = cl_fid.copy()
    _, binned = rpb.report_a4("synthetic", resid, fid, nl, lmax)
    assert abs(binned[(2, 10)] - scale) < 0.06 * scale + 0.02
