"""lensing_regime_amplified.py (cold review 2026-12-09, S3/S4): deflection scale and band-limit transfer."""
import numpy as np


def test_rms_deflection_single_multipole():
    from lensing_regime_amplified import rms_deflection

    cl = np.zeros(16)
    cl[5] = 2.0e-6
    expect = np.sqrt(11 / (4 * np.pi) * 30 * 2.0e-6)
    assert np.isclose(rms_deflection(cl, 16), expect, rtol=1e-12)


def test_zero_phi_leaves_the_band_unchanged_and_lensing_moves_power():
    from lensing_regime_amplified import transfer

    lmax = 16
    ell = np.arange(3 * lmax)
    cl_tt = np.where(ell >= 2, 1.0 / np.maximum(ell, 1) ** 2, 0.0)
    cl_pp = np.where(np.arange(lmax) >= 2, 1e-3 / np.maximum(np.arange(lmax), 1) ** 4, 0.0)

    r_trunc, r_ext, rms = transfer(cl_tt, 0.0 * cl_pp, lmax, 1, 3, 32, 2, 0)
    assert rms == 0.0
    assert np.allclose(r_trunc[2:], 1.0, atol=1e-6)
    # The extended input carries power to l = 47 on an nside-32 grid, so HEALPix quadrature
    # leaks ~1e-4 of it into the band; at the production nside_hi = 256 this is far smaller.
    assert np.allclose(r_ext[2:], 1.0, atol=1e-3)

    r_trunc, r_ext, rms = transfer(cl_tt, cl_pp, lmax, 1, 3, 32, 2, 0)
    assert rms > 0.0
    # The truncated input can only lose in-band power near the band edge; the extended
    # input gains some back from l >= lmax, so it sits above the truncated one there.
    assert np.mean(r_ext[lmax - 4:]) > np.mean(r_trunc[lmax - 4:])
