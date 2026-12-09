"""Scripts that re-implement the spectrum conditionals must read the prior each block
actually used off the chain (ROADMAP standing rule; audit of 2026-11-28 after the
rescale-move bug, where a flat-prior derivation was run under nu = 30).

validate_coverage_rank_nulls.prior_of assumed Block 1 (C_l^TT) is always flat, which
stopped being true when the strict ensembles put a nu = 30 prior on it
(--cl_prior_nu, saved as `cl_prior_nu` / `cl_tt_fid`). exact_dense_alm_reference
samples the flat-C_l posterior only, so it must refuse a strict chain.
"""
import numpy as np
import pytest

LMAX = 8


def _chain(tmp_path, cl_prior_nu, cl_phiphi_prior_nu=np.nan):
    f = tmp_path / "chain_r000.npz"
    np.savez(f, lmax=LMAX,
             cl_prior_nu=cl_prior_nu, cl_tt_fid=np.linspace(1.0, 2.0, LMAX + 2),
             cl_phiphi_prior_nu=cl_phiphi_prior_nu,
             cl_phiphi_fid=np.linspace(3.0, 4.0, LMAX + 2))
    return np.load(f)


def test_prior_of_reads_the_cl_tt_prior_of_a_strict_chain(tmp_path):
    from validate_coverage_rank_nulls import alpha_of, prior_of

    from diffcmb.alm_utils import invgamma_shape_for_spectrum

    d = _chain(tmp_path, cl_prior_nu=30.0)
    a0, b0 = prior_of(d, "cl_TT")
    assert a0 == 15.0
    np.testing.assert_allclose(b0, 30.0 * np.linspace(1.0, 2.0, LMAX + 2)[:LMAX])
    np.testing.assert_allclose(alpha_of(d, "cl_TT"),
                               invgamma_shape_for_spectrum(LMAX, a0=15.0))


@pytest.mark.parametrize("nu", [np.nan, 0.0])
def test_prior_of_is_flat_for_a_flat_cl_tt_chain(tmp_path, nu):
    from validate_coverage_rank_nulls import prior_of

    a0, b0 = prior_of(_chain(tmp_path, cl_prior_nu=nu), "cl_TT")
    assert a0 == -1.0 and not b0.any()


def test_prior_of_is_flat_for_a_chain_without_the_key(tmp_path):
    from validate_coverage_rank_nulls import prior_of

    f = tmp_path / "old.npz"
    np.savez(f, lmax=LMAX)
    a0, b0 = prior_of(np.load(f), "cl_TT")
    assert a0 == -1.0 and not b0.any()


def test_prior_of_keeps_the_two_blocks_apart(tmp_path):
    from validate_coverage_rank_nulls import prior_of

    d = _chain(tmp_path, cl_prior_nu=np.nan, cl_phiphi_prior_nu=6.0)
    assert prior_of(d, "cl_TT")[0] == -1.0
    assert prior_of(d, "cl_phiphi")[0] == 3.0


def test_dense_reference_refuses_a_strict_chain(tmp_path):
    from exact_dense_alm_reference import require_flat_cl_prior

    with pytest.raises(SystemExit, match="flat"):
        require_flat_cl_prior(_chain(tmp_path, cl_prior_nu=30.0))
    require_flat_cl_prior(_chain(tmp_path, cl_prior_nu=np.nan))


def test_flat_prior_mean_references_refuse_a_strict_chain(tmp_path):
    """fig2 and the band-edge diagnostic compare against S/(k-4), the posterior mean
    under the FLAT C_l prior; a strict chain must be refused, not compared."""
    from diagnose_alm_band_edge import cl_ratio_per_chain
    from fig2_bias_reduction import sky_biases

    from diffcmb.alm_utils import packed_length

    f = tmp_path / "chain_r000.npz"
    np.savez(f, lmax=LMAX, nside=LMAX, cl_prior_nu=30.0,
             alm_true_packed=np.ones(packed_length(LMAX)),
             alm_samples=np.zeros((4, packed_length(LMAX) + LMAX - 2)))
    with pytest.raises(SystemExit, match="flat C_l prior only"):
        cl_ratio_per_chain(str(f), LMAX)
    with pytest.raises(SystemExit, match="flat C_l prior only"):
        sky_biases(str(f), str(f))


def test_coverage_footnote_matches_the_chains_spectrum_priors():
    """aggregate_coverage_ranks said 'the implied C_l prior is improper flat' even for strict
    chains, whose calibrated spectrum test is strict_sbc_ranks.py."""
    from aggregate_coverage_ranks import spectrum_prior_note

    assert "strict_sbc_ranks.py" in spectrum_prior_note([True, True])
    assert "improper" not in spectrum_prior_note([True, True])
    assert "flat and improper" in spectrum_prior_note([False, False])
    assert "mix" in spectrum_prior_note([True, False])
