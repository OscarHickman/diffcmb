"""Between-chain R-hat for job 3 (scripts/diagnostics/multichain_rhat.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts", "diagnostics"))
import multichain_rhat as mr  # noqa: E402
from review_chain_checks import packed_lm  # noqa: E402

LMAX = 12
N_DRAW = 600


def _write_chain(path, rng, shift=0.0, truth_seed=0):
    L, m, _ = packed_lm(LMAX)
    n = len(L)
    truth = np.random.default_rng(truth_seed)
    np.savez(path,
             lmax=LMAX,
             alm_samples=np.c_[rng.normal(shift, 1.0, (N_DRAW, LMAX - 2)),
                               rng.normal(shift, 1.0, (N_DRAW, n))],
             phi_samples=rng.normal(shift, 1.0, (N_DRAW, n)),
             cl_phiphi_samples=np.exp(rng.normal(shift, 0.1, (N_DRAW, LMAX - 2))),
             alm_true_packed=truth.normal(size=n),
             phi_true_packed=truth.normal(size=n))


def _sky(tmp_path, shifts, truth_seeds=None):
    c0 = tmp_path / "ens"
    mu = tmp_path / "multi"
    c0.mkdir()
    mu.mkdir()
    truth_seeds = truth_seeds or [0] * len(shifts)
    rng = np.random.default_rng(1)
    _write_chain(c0 / "chain_r005.npz", rng, shifts[0], truth_seeds[0])
    for k, (s, t) in enumerate(zip(shifts[1:], truth_seeds[1:]), start=1):
        _write_chain(mu / f"chain_r005_c{k}.npz", rng, s, t)
    return str(c0), str(mu)


def test_rhat_is_one_for_chains_from_the_same_distribution():
    x = np.random.default_rng(0).normal(size=(4, 2000, 50))
    rh = mr.multichain_rank_rhat(x)
    assert np.all(rh < 1.01)


def test_rhat_flags_one_chain_stuck_elsewhere():
    x = np.random.default_rng(0).normal(size=(4, 2000, 5))
    x[2] += 1.0  # expected R-hat ~ sqrt(1 + var(chain means)) = sqrt(1 + 3/16) ~ 1.09
    assert np.all(mr.multichain_rank_rhat(x) > 1.05)
    assert np.all(mr.mean_separation(x) > 0.5)


def test_rhat_flags_one_chain_too_narrow():
    """A chain stuck in part of the posterior shows in the folded (tail) R-hat."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 2000, 5))
    x[1] *= 0.2
    assert np.all(mr.multichain_rank_rhat(x) > 1.05)


def test_end_to_end_mixed_sky_passes(tmp_path):
    c0, mu = _sky(tmp_path, [0.0, 0.0, 0.0, 0.0])
    out = tmp_path / "rhat.npz"
    assert mr.main(["--chain0", c0, "--multi", mu, "--out", str(out)]) == 0
    d = np.load(out)
    assert int(d["r005_n_chains"]) == 4
    for k in ("cltt", "clpp", "alm_power", "phi_power"):
        assert np.max(d[f"r005_rhat_{k}"]) < 1.02


def test_end_to_end_trapped_chain_is_flagged(tmp_path, capsys):
    c0, mu = _sky(tmp_path, [0.0, 0.0, 2.0, 0.0])
    out = tmp_path / "rhat.npz"
    mr.main(["--chain0", c0, "--multi", mu, "--out", str(out)])
    d = np.load(out)
    assert np.max(d["r005_rhat_cltt"]) > 1.1
    assert "ABOVE TARGET" in capsys.readouterr().out


def test_refuses_chains_from_different_skies(tmp_path):
    c0, mu = _sky(tmp_path, [0.0, 0.0], truth_seeds=[0, 7])
    with pytest.raises(SystemExit, match="different sky"):
        mr.main(["--chain0", c0, "--multi", mu, "--out", str(tmp_path / "x.npz")])
