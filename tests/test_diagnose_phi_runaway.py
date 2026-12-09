"""diagnose_phi_runaway.py (ROADMAP T1.2a / decision 1): labels, pairing and the rescale guard."""
import numpy as np
import pytest

LMAX = 64
N = 600


def _chain(path, offset_start, offset_end, sd=0.01, seed=0, truth_seed=0, **meta):
    rng = np.random.default_rng(seed)
    truth = np.exp(np.random.default_rng(truth_seed).normal(-15.0, 0.3, LMAX))
    ramp = np.linspace(offset_start, offset_end, N)[:, None]
    s = np.log(truth[2:LMAX])[None, :] + ramp + rng.normal(0.0, sd, (N, LMAX - 2))
    np.savez(path, lmax=LMAX, cl_phiphi_samples=s, cl_phiphi_true=truth, **meta)


def test_labels_follow_the_documented_rules():
    from diagnose_phi_runaway import label

    assert label([0.1, 0.4, 0.7, 0.8, 0.8, 0.8], 20.0) == "runaway"   # climbs 0.7
    assert label([0.4, 0.4, 0.4, 0.4, 0.4, 0.4], 5.0) == "frozen"     # flat, |z| >= 3
    assert label([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], -1.0) == "clean"


def test_an_early_jump_to_a_high_plateau_is_a_runaway():
    """No-mask r031 of the scale-0.03 rescale run jumped within the first sixth, so its
    climb from the first sixth (0.41) missed the 0.5 rule and it was labelled frozen."""
    from diagnose_phi_runaway import label

    assert label([0.52, 1.03, 0.87, 1.09, 1.02, 0.93], 13.2) == "runaway"
    assert label([0.27, 0.27, 0.25, 0.29, 0.31, 0.29], 6.1) == "frozen"   # mild offset stays frozen
    assert label([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], 1.0) == "clean"          # high but not significant


def test_pairs_skies_and_counts(tmp_path, capsys):
    from diagnose_phi_runaway import main

    run, base = tmp_path / "run", tmp_path / "base"
    run.mkdir(), base.mkdir()
    _chain(run / "chain_r000.npz", 0.0, 0.0, sd=0.2)
    _chain(base / "chain_r000.npz", 0.2, 2.0, seed=1)
    main([str(run), "--baseline", str(base)])
    out = capsys.readouterr().out
    assert "| clean | baseline end" in out and "runaway" in out
    assert "1 skies: 0 runaway, 0 frozen, 1 clean" in out
    assert "baseline, same 1 skies: 1 runaway" in out


def test_refuses_a_pair_with_different_truths(tmp_path):
    from diagnose_phi_runaway import main

    run, base = tmp_path / "run", tmp_path / "base"
    run.mkdir(), base.mkdir()
    _chain(run / "chain_r000.npz", 0.0, 0.0)
    _chain(base / "chain_r000.npz", 0.0, 0.0, truth_seed=1)
    with pytest.raises(SystemExit, match="not the same sky"):
        main([str(run), "--baseline", str(base)])


def test_refuses_pre_fix_rescale_chains(tmp_path):
    from diagnose_phi_runaway import main

    _chain(tmp_path / "chain_r000.npz", 0.0, 0.0, phi_rescale_move=True)
    with pytest.raises(ValueError, match="before the 2026-11-28"):
        main([str(tmp_path)])
    _chain(tmp_path / "chain_r000.npz", 0.0, 0.0, phi_rescale_move=True, phi_rescale_move_version=2)
    main([str(tmp_path)])
