"""fig_joint_coupling.py (cold review A2): block extraction and significance on synthetic input."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "paper"))
import fig_joint_coupling as fjc  # noqa: E402

BINS = [(2, 10), (10, 30), (30, 60), (60, 64)] * 2
BLOCKS = ["C_l^TT"] * 4 + ["C_L^phiphi"] * 4


def _corr(n_sky, cell, value, rng):
    c = np.tile(np.eye(8), (n_sky, 1, 1)) + 0.01 * rng.standard_normal((n_sky, 8, 8))
    i, j = cell
    c[:, i, 4 + j] += value
    return c


def test_cross_block_picks_tt_rows_and_phi_columns():
    rng = np.random.default_rng(0)
    c = _corr(48, (2, 2), 0.1, rng)
    mean, se = fjc.cross_block(c)
    assert mean.shape == (4, 4)
    assert abs(mean[2, 2] - 0.1) < 0.01
    sig = fjc.significant(mean, se)
    assert sig[2, 2] and sig.sum() == 1


def test_no_signal_marks_nothing():
    rng = np.random.default_rng(1)
    mean, se = fjc.cross_block(_corr(48, (0, 0), 0.0, rng))
    assert not fjc.significant(mean, se).any()


def test_main_writes_both_panels(tmp_path):
    rng = np.random.default_rng(2)
    vs = tmp_path / "vs.npz"
    np.savez(vs, bins=np.array(BINS), bin_blocks=np.array(BLOCKS),
             corr_exact=_corr(48, (2, 2), 0.02, rng), corr_learned=_corr(48, (2, 2), 0.12, rng))
    fjc.main(["--vs", str(vs), "--checks", str(tmp_path), "--outdir", str(tmp_path / "out")])
    assert {"joint_coupling_reference.pdf", "joint_coupling_learned.pdf"} <= set(os.listdir(tmp_path / "out"))
