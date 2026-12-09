"""review_chain_checks.py (cold review 2026-12-09: F2, W9, S2) on synthetic chains."""
import numpy as np

LMAX = 8


def test_packed_lm_matches_the_package_layout():
    from review_chain_checks import packed_lm

    from diffcmb.alm_utils import packed_length
    from diffcmb.lensing import _packed_coord_multipole

    L, m, is_real = packed_lm(LMAX)
    assert L.size == packed_length(LMAX)
    assert np.array_equal(L, _packed_coord_multipole(LMAX))
    assert np.all(m[~is_real] >= 1) and np.all(m <= L)


def test_field_power_matches_compute_sl_phi_np():
    from review_chain_checks import BINS, field_power_bins, packed_lm

    from diffcmb.lensing import compute_sl_phi_np

    L, m, _ = packed_lm(LMAX)
    x = np.random.default_rng(1).normal(size=(3, L.size))
    got = field_power_bins(x, L, m, LMAX)
    for i in range(3):
        S = compute_sl_phi_np(x[i], LMAX) / (2.0 * np.arange(LMAX) + 1.0)
        want = [S[lo:min(hi, LMAX)].mean() for lo, hi in BINS if lo < LMAX]
        assert np.allclose(got[i, :len(want)], want, rtol=1e-12)


def test_mode_z_reads_calibration_and_overconfidence():
    from review_chain_checks import mode_z

    rng = np.random.default_rng(2)
    n_sky, n_draw, n_mode = 200, 400, 30
    z_ok, z_narrow = [], []
    for _ in range(n_sky):
        mu = rng.normal(size=n_mode)                    # posterior mean, sd 1
        truth = mu + rng.normal(size=n_mode)            # truth ~ posterior
        draws = mu + rng.normal(size=(n_draw, n_mode))
        z_ok.append(mode_z(draws, truth))
        z_narrow.append(mode_z(mu + 0.7 * rng.normal(size=(n_draw, n_mode)), truth))
    assert abs(np.std(z_ok) - 1.0) < 0.03
    assert np.std(z_narrow) > 1.3


def _ar1(rng, n, rho, k):
    x = np.empty((n, k))
    x[0] = rng.normal(size=k)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=k)
    return x


def test_shift_null_is_wider_than_iid_for_autocorrelated_draws():
    from review_chain_checks import null_abs95

    rng = np.random.default_rng(3)
    xs = [_ar1(rng, 600, 0.98, 4) for _ in range(6)]
    ys = [_ar1(rng, 600, 0.98, 4) for _ in range(6)]
    iid = null_abs95(xs, ys, 200, rng, "iid")
    shift = null_abs95(xs, ys, 200, rng, "shift")
    assert np.all(shift > 2.0 * iid)


def test_main_runs_on_a_synthetic_ensemble(tmp_path, capsys):
    from review_chain_checks import main, packed_lm

    L, _, _ = packed_lm(LMAX)
    rng = np.random.default_rng(4)
    for r in range(4):
        truth = rng.normal(size=L.size)
        np.savez(tmp_path / f"chain_r{r:03d}.npz", lmax=LMAX,
                 phi_samples=truth + rng.normal(size=(120, L.size)),
                 phi_true_packed=truth,
                 alm_samples=np.hstack([rng.normal(-1, 0.1, size=(120, LMAX - 2)),
                                        truth + rng.normal(size=(120, L.size))]),
                 alm_true_packed=truth,
                 cl_phiphi_samples=rng.normal(-1, 0.1, size=(120, LMAX - 2)))
    main(["--indir", str(tmp_path), "--out", str(tmp_path / "o.npz"), "--n_rep", "20",
          "--thin_iid", "3"])
    out = capsys.readouterr().out
    assert "F2 phi_LM" in out and "W9" in out and "S^phi_L" in out
    d = np.load(tmp_path / "o.npz")
    assert d["z_phi"].shape == (4, L.size) and d["r_sphi"].shape == (4, 4)
