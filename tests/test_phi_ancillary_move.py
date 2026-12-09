"""Tests for the ancillary (non-centred) joint (phi, C_L^phiphi) rescaling move.

Why this move exists
--------------------
Block 3 samples phi at fixed C_L^phiphi; Block 4 draws C_L^phiphi | phi. That
pair is a *centred* parameterisation of a variance-and-amplitude model, and it
funnels: job 11836793 (2026-08-24) measured worst lag-1 autocorrelation 0.945
with Block 4 on against 0.557 with it off, at an otherwise identical lmax=64
configuration that had passed the equilibration gate.

The move implemented here is the ancillary half of an ancillary-sufficient
interweaving strategy (Yu & Meng; the "ancillary vs sufficient
reparameterisation" of Millea, Anderes & Wandelt 2020, arXiv:2002.00965, and
the direct analogue of Racine et al. 2016's joint move for the (a_lm, C_l)
Gibbs funnel, arXiv:1512.06619). It holds xi = phi / sqrt(C) fixed and slides
(phi, C) along the funnel axis:

    phi -> alpha_L * phi ,   C_L -> alpha_L^2 * C_L

Because S_L(alpha*phi) = alpha^2 * S_L(phi), the Gaussian prior exponent
S_L / (2 C_L) is exactly invariant under this map -- that invariance is the
defining property and is asserted directly below.

Acceptance ratio
----------------
The composite chain must target the SAME joint density that Block 4's exact
conditional already implies. Block 4 draws C_L | phi ~ InvGamma(L - 0.5,
S_L / 2), which corresponds to

    log p(phi, C) = -psi(phi) - 0.5 * sum_L [ S_L(phi)/C_L + (2L+1) ln C_L ]

up to a constant, i.e. a flat (improper) prior on C_L. The packed phi vector
carries n_L = (L+1) real + (L-1) imaginary = 2L coordinates at multipole L, so
the map's Jacobian is prod_L alpha_L^(2L) * alpha_L^2. Combining,

    log A = -[psi(phi') - psi(phi)] + sum_L ln alpha_L

which the tests below verify against an independent brute-force evaluation
rather than trusting the derivation.
"""
import numpy as np
import pytest


def _has_deps():
    try:
        import healpy  # noqa: F401
        import scipy  # noqa: F401
        return True
    except Exception:
        return False


skip_no_deps = pytest.mark.skipif(not _has_deps(), reason="healpy/scipy unavailable")


from diffcmb.alm_utils import packed_sizes as _packed_sizes


def _coord_L_and_weight(lmax):
    """Multipole and S_L weight of every coordinate in the packed phi layout.

    Mirrors lensing.py::compute_sl_phi_np's traversal exactly: real parts for
    L=2..lmax-1 and m=0..L (weight 1 at m=0, else 2), then imaginary parts for
    m>=1 (weight 2). Written out independently here so the tests do not
    inherit an indexing bug from the module under test.
    """
    L_arr, w_arr = [], []
    for L in range(2, lmax):
        for m in range(L + 1):
            L_arr.append(L)
            w_arr.append(1.0 if m == 0 else 2.0)
    for L in range(2, lmax):
        for _m in range(1, L + 1):
            L_arr.append(L)
            w_arr.append(2.0)
    return np.array(L_arr), np.array(w_arr)


def _brute_force_log_target(phi, cl_full, lmax, neg_log_lik_fn):
    """log p(phi, C) up to an additive constant, from the definition in the
    module docstring. Deliberately a separate, naive implementation."""
    L_arr, w_arr = _coord_L_and_weight(lmax)
    total = -neg_log_lik_fn(phi)
    for L in range(2, lmax):
        sel = L_arr == L
        S_L = float(np.sum(w_arr[sel] * phi[sel] ** 2))
        C_L = float(cl_full[L])
        total += -0.5 * (S_L / C_L + (2 * L + 1) * np.log(C_L))
    return total


@skip_no_deps
def test_rescale_move_leaves_prior_exponent_exactly_invariant():
    """The defining property: S_L/C_L is unchanged by the move, for every L.

    If this fails the move is not sliding along the funnel axis and the whole
    construction is pointless, whatever the acceptance ratio says.
    """
    from diffcmb.lensing import compute_sl_phi_np, sample_phi_amplitude_rescale

    lmax = 6
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(0)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = 1e-6

    res = sample_phi_amplitude_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=lambda p: 0.0,
        rng=np.random.default_rng(1),
        proposal_scale=0.4,
    )

    S_old = compute_sl_phi_np(phi, lmax)
    S_new = compute_sl_phi_np(res.phi_proposed, lmax)
    for L in range(2, lmax):
        np.testing.assert_allclose(
            S_new[L] / res.cl_phiphi_proposed[L],
            S_old[L] / cl_full[L],
            rtol=1e-12,
            err_msg=f"prior exponent S_L/C_L not invariant at L={L}",
        )


@skip_no_deps
def test_rescale_move_acceptance_ratio_matches_brute_force_target():
    """log_accept_ratio must equal the brute-force joint-target difference plus
    the analytic Jacobian -- the independent-reference discipline."""
    from diffcmb.lensing import sample_phi_amplitude_rescale

    lmax = 6
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(2)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = np.geomspace(1e-6, 1e-8, lmax - 2)
    data = rng.normal(0.0, 1e-3, size=n_real + n_imag)

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / (1e-3 ** 2)

    res = sample_phi_amplitude_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(3),
        proposal_scale=0.3,
    )

    lp_old = _brute_force_log_target(phi, cl_full, lmax, neg_log_lik_fn)
    lp_new = _brute_force_log_target(
        res.phi_proposed, res.cl_phiphi_proposed, lmax, neg_log_lik_fn
    )
    # Jacobian: n_L = 2L+1 phi coordinates plus the single C_L, which scales
    # as alpha^2 -> exponent (2L+1) + 2 per multipole.
    log_jac = sum((2 * L + 3) * res.log_alpha[L - 2] for L in range(2, lmax))
    expected = lp_new - lp_old + log_jac

    np.testing.assert_allclose(res.log_accept_ratio, expected, rtol=1e-9, atol=1e-9)


@skip_no_deps
def test_rescale_move_with_zero_proposal_scale_is_identity_and_always_accepts():
    from diffcmb.lensing import sample_phi_amplitude_rescale

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(4)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = 1e-6

    calls = []

    def neg_log_lik_fn(p):
        calls.append(p)
        return 0.5 * float(np.sum(p ** 2)) / (1e-3 ** 2)

    res = sample_phi_amplitude_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(5),
        proposal_scale=0.0,
    )

    assert res.accepted
    np.testing.assert_allclose(res.log_alpha, 0.0, atol=0.0)
    np.testing.assert_allclose(res.phi, phi, rtol=0, atol=0)
    np.testing.assert_allclose(res.cl_phiphi, cl_full, rtol=0, atol=0)
    np.testing.assert_allclose(res.log_accept_ratio, 0.0, atol=1e-12)


@skip_no_deps
def test_rescale_move_rejects_and_returns_current_state_unchanged():
    """A guaranteed-reject move must hand back the *current* state, not the
    proposal -- the failure mode that would silently corrupt a chain."""
    from diffcmb.lensing import sample_phi_amplitude_rescale

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(6)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = 1e-6

    # An astronomically steep likelihood at the current point makes any
    # nonzero rescaling infinitely worse, so the move must always reject.
    def neg_log_lik_fn(p):
        return 0.0 if np.array_equal(p, phi) else 1e300

    res = sample_phi_amplitude_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(7),
        proposal_scale=0.5,
    )

    assert not res.accepted
    np.testing.assert_allclose(res.phi, phi, rtol=0, atol=0)
    np.testing.assert_allclose(res.cl_phiphi, cl_full, rtol=0, atol=0)


@skip_no_deps
def test_rescale_move_preserves_stationary_distribution_of_exact_gibbs_chain():
    """The invariance test that actually matters.

    On a tractable model whose two Gibbs conditionals are known exactly, adding
    the rescaling move to an already-exact chain must not move the stationary
    distribution. Reference chain = exact Gibbs alone; test chain = exact Gibbs
    + the move. If the acceptance ratio or Jacobian is wrong, the test chain's
    C_L marginal shifts and the comparison fails.

    Model: phi ~ N(0, C) in the packed S_L metric (the code's own prior),
    d | phi ~ N(phi, sigma^2 I), flat prior on C. Then
      C_L | phi ~ InvGamma(L - 0.5, S_L/2)                (Block 4, exact)
      phi_i | C, d ~ N(mu_i, 1/prec_i),
          prec_i = 1/sigma^2 + w_i / C_{L_i},  mu_i = (d_i/sigma^2)/prec_i
    """
    from scipy import stats

    from diffcmb.lensing import (
        sample_cl_phiphi_given_phi,
        sample_phi_amplitude_rescale,
    )

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    n = n_real + n_imag
    L_arr, w_arr = _coord_L_and_weight(lmax)
    sigma = 1.0e-3
    data = np.random.default_rng(10).normal(0.0, 1.0e-3, size=n)

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / sigma ** 2

    def draw_phi_given_cl(cl_full, rng):
        prec = 1.0 / sigma ** 2 + w_arr / cl_full[L_arr]
        mu = (data / sigma ** 2) / prec
        return rng.normal(mu, 1.0 / np.sqrt(prec))

    def run_chain(with_move, seed, n_iter=6000):
        rng = np.random.default_rng(seed)
        cl_full = np.zeros(lmax)
        cl_full[2:] = 1.0e-6
        phi = draw_phi_given_cl(cl_full, rng)
        trace = []
        for it in range(n_iter):
            cl_full = cl_full.copy()
            cl_full[2:lmax] = np.exp(sample_cl_phiphi_given_phi(phi, lmax, rng))
            phi = draw_phi_given_cl(cl_full, rng)
            if with_move:
                res = sample_phi_amplitude_rescale(
                    phi, cl_full, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.25,
                )
                phi, cl_full = res.phi, res.cl_phiphi
            if it >= 1000:
                trace.append(np.log(cl_full[2]))
        return np.array(trace)

    ref = run_chain(with_move=False, seed=100)
    tst = run_chain(with_move=True, seed=200)

    # Thin hard before the KS test: consecutive Gibbs draws are autocorrelated,
    # so an unthinned KS p-value is anti-conservative and would make this test
    # flaky rather than sensitive.
    ref_t, tst_t = ref[::10], tst[::10]
    p = float(stats.ks_2samp(ref_t, tst_t).pvalue)

    assert p > 0.01, (
        f"stationary distribution of ln C_2 shifted when the rescaling move was "
        f"added (KS p={p:.4g}); the move does not leave the target invariant. "
        f"ref mean={ref.mean():.4f} sd={ref.std():.4f}; "
        f"test mean={tst.mean():.4f} sd={tst.std():.4f}"
    )
    # A KS test can pass on badly-estimated tails; pin the first two moments too.
    np.testing.assert_allclose(tst.mean(), ref.mean(), atol=0.15)
    np.testing.assert_allclose(tst.std(), ref.std(), rtol=0.20)


@skip_no_deps
def test_rescale_move_actually_accepts_sometimes_on_a_realistic_target():
    """A move that never accepts is invariant but useless -- guard against
    shipping a preconditioner-shaped no-op."""
    from diffcmb.lensing import (
        sample_cl_phiphi_given_phi,
        sample_phi_amplitude_rescale,
    )

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    n = n_real + n_imag
    L_arr, w_arr = _coord_L_and_weight(lmax)
    sigma = 1.0e-3
    rng = np.random.default_rng(11)
    data = rng.normal(0.0, 1.0e-3, size=n)

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / sigma ** 2

    cl_full = np.zeros(lmax)
    cl_full[2:] = 1.0e-6
    prec = 1.0 / sigma ** 2 + w_arr / cl_full[L_arr]
    phi = rng.normal((data / sigma ** 2) / prec, 1.0 / np.sqrt(prec))

    n_accept = 0
    for _ in range(300):
        cl_full = cl_full.copy()
        cl_full[2:lmax] = np.exp(sample_cl_phiphi_given_phi(phi, lmax, rng))
        res = sample_phi_amplitude_rescale(
            phi, cl_full, lmax,
            neg_log_lik_fn=neg_log_lik_fn,
            rng=rng,
            proposal_scale=0.1,
        )
        phi, cl_full = res.phi, res.cl_phiphi
        n_accept += int(res.accepted)

    assert n_accept > 15, (
        f"only {n_accept}/300 rescaling moves accepted at proposal_scale=0.1 -- "
        "the move is effectively a no-op"
    )


# ---------------------------------------------------------------------------
# Proper conjugate prior on C_L^phiphi (cl_phiphi_prior_nu), 2026-11-28.
#
# Every production RESCALE=1 run (ROADMAP decision 1, jobs 12377522-29 and
# 12377581-612) used Block 4's proper InvGamma(nu/2, nu C_fid/2) prior at
# nu = 30, but the move's acceptance ratio was derived for the flat prior only.
# Under C -> alpha^2 C the proper prior contributes
#     -(nu + 2) ln alpha_L - (nu C_fid_L / (2 C_L)) (alpha_L^-2 - 1)
# per multipole on top of the flat case's +2 ln alpha_L; without it the move targets the flat-prior posterior, whose
# phi amplitude has no restoring force, and every one of the 21 finished
# rescale skies sat high in C_L^phiphi [30,60) (logs/diagnose_phi_runaway_rescale21_20261128.log).
# ---------------------------------------------------------------------------

def _brute_force_log_target_proper(phi, cl_full, lmax, neg_log_lik_fn, nu, cl_fid):
    """_brute_force_log_target plus log InvGamma(C_L; nu/2, nu C_fid/2) per L."""
    total = _brute_force_log_target(phi, cl_full, lmax, neg_log_lik_fn)
    for L in range(2, lmax):
        C_L = float(cl_full[L])
        total += -(0.5 * nu + 1.0) * np.log(C_L) - 0.5 * nu * float(cl_fid[L]) / C_L
    return total


@skip_no_deps
def test_rescale_move_acceptance_ratio_matches_brute_force_target_with_proper_prior():
    from diffcmb.lensing import sample_phi_amplitude_rescale

    lmax = 6
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(22)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = np.geomspace(1e-6, 1e-8, lmax - 2)
    cl_fid = cl_full * np.linspace(0.5, 2.0, lmax)
    data = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    nu = 30.0

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / (1e-3 ** 2)

    res = sample_phi_amplitude_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(23),
        proposal_scale=0.3,
        prior_nu=nu,
        cl_phiphi_fid=cl_fid,
    )
    lp_old = _brute_force_log_target_proper(phi, cl_full, lmax, neg_log_lik_fn, nu, cl_fid)
    lp_new = _brute_force_log_target_proper(
        res.phi_proposed, res.cl_phiphi_proposed, lmax, neg_log_lik_fn, nu, cl_fid
    )
    log_jac = sum((2 * L + 3) * res.log_alpha[L - 2] for L in range(2, lmax))
    np.testing.assert_allclose(res.log_accept_ratio, lp_new - lp_old + log_jac,
                               rtol=1e-9, atol=1e-9)


@skip_no_deps
def test_rescale_move_requires_fiducial_with_proper_prior():
    from diffcmb.lensing import sample_phi_amplitude_rescale

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    cl_full = np.full(lmax, 1e-6)
    with pytest.raises(ValueError, match="cl_phiphi_fid"):
        sample_phi_amplitude_rescale(
            np.full(n_real + n_imag, 1e-3), cl_full, lmax,
            neg_log_lik_fn=lambda p: 0.0, rng=np.random.default_rng(0),
            proposal_scale=0.1, prior_nu=30.0,
        )


@skip_no_deps
def test_rescale_move_preserves_stationary_distribution_with_proper_prior():
    """As the flat-prior invariance test, with Block 4 and the move both at the
    nu = 30 conjugate prior of the production RESCALE=1 runs. The data are
    weak (sigma 3x the prior sd) so the prior dominates C_L, as at A_phi = 1;
    mutation check (2026-11-28): the move without the prior term (the code
    before that date) widens the bin-mean ln C_L marginal 1.84x, shifts it
    +0.09 and fails KS at p ~ 1e-13 here; the brute-force ratio test above
    is the sharper check (it also caught a -nu vs -(nu+2) slip)."""
    from scipy import stats

    from diffcmb.lensing import (
        sample_cl_phiphi_given_phi,
        sample_phi_amplitude_rescale,
    )

    lmax = 5
    n_real, n_imag = _packed_sizes(lmax)
    n = n_real + n_imag
    L_arr, w_arr = _coord_L_and_weight(lmax)
    sigma = 3.0e-3
    nu = 30.0
    cl_fid = np.full(lmax, 1.0e-6)
    data = np.random.default_rng(12).normal(0.0, 1.0e-3, size=n)

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / sigma ** 2

    def draw_phi_given_cl(cl_full, rng):
        prec = 1.0 / sigma ** 2 + w_arr / cl_full[L_arr]
        mu = (data / sigma ** 2) / prec
        return rng.normal(mu, 1.0 / np.sqrt(prec))

    def run_chain(with_move, seed, n_iter=8000):
        rng = np.random.default_rng(seed)
        cl_full = cl_fid.copy()
        phi = draw_phi_given_cl(cl_full, rng)
        trace = []
        for it in range(n_iter):
            cl_full = cl_full.copy()
            cl_full[2:lmax] = np.exp(sample_cl_phiphi_given_phi(
                phi, lmax, rng, prior_nu=nu, cl_phiphi_fid=cl_fid))
            phi = draw_phi_given_cl(cl_full, rng)
            if with_move:
                res = sample_phi_amplitude_rescale(
                    phi, cl_full, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.25,
                    prior_nu=nu,
                    cl_phiphi_fid=cl_fid,
                )
                phi, cl_full = res.phi, res.cl_phiphi
            if it >= 1000:
                trace.append(np.log(cl_full[2:lmax]).mean())
        return np.array(trace)

    ref = run_chain(with_move=False, seed=300)
    tst = run_chain(with_move=True, seed=400)
    p = float(stats.ks_2samp(ref[::10], tst[::10]).pvalue)
    assert p > 0.01, (
        f"proper-prior stationary distribution shifted by the move (KS p={p:.4g}); "
        f"ref mean={ref.mean():.4f}, test mean={tst.mean():.4f}"
    )
    np.testing.assert_allclose(tst.mean(), ref.mean(), atol=0.05)
    np.testing.assert_allclose(tst.std(), ref.std(), rtol=0.20)


def test_rescale_metadata_check_refuses_pre_fix_chains(tmp_path):
    """Chains made with the move before the 2026-11-28 prior fix carry no
    `phi_rescale_move_version`; every reader must refuse them."""
    from rescale_guard import PHI_RESCALE_MOVE_VERSION, require_valid_phi_rescale

    def chain(**kw):
        f = tmp_path / f"c{len(list(tmp_path.iterdir()))}.npz"
        np.savez(f, lmax=5, **kw)
        return np.load(f)

    require_valid_phi_rescale(chain(), "old-format chain, no move keys")
    require_valid_phi_rescale(chain(phi_rescale_move=False), "move off")
    require_valid_phi_rescale(
        chain(phi_rescale_move=True, phi_rescale_move_version=PHI_RESCALE_MOVE_VERSION), "fixed")
    with pytest.raises(ValueError, match="before the 2026-11-28"):
        require_valid_phi_rescale(chain(phi_rescale_move=True), "buggy")
    with pytest.raises(ValueError, match="before the 2026-11-28"):
        require_valid_phi_rescale(chain(phi_rescale_move=True, phi_rescale_move_version=1), "v1")


# ---------------------------------------------------------------------------
# Band-shared ancillary rescaling move (sample_phi_band_rescale), 2026-12-09.
# ---------------------------------------------------------------------------


@skip_no_deps
def test_resolve_phi_rescale_bands_defaults_and_validation():
    from diffcmb.lensing import resolve_phi_rescale_bands

    assert resolve_phi_rescale_bands(64) == ((2, 10), (10, 30), (30, 60), (60, 64))
    assert resolve_phi_rescale_bands(60) == ((2, 10), (10, 30), (30, 60))
    assert resolve_phi_rescale_bands(6) == ((2, 6),)

    with pytest.raises(ValueError, match="lmax must be >= 3"):
        resolve_phi_rescale_bands(2)
    with pytest.raises(ValueError, match="2 <= lo < hi <= lmax"):
        resolve_phi_rescale_bands(10, bands=[(1, 5)])
    with pytest.raises(ValueError, match="2 <= lo < hi <= lmax"):
        resolve_phi_rescale_bands(10, bands=[(4, 11)])
    with pytest.raises(ValueError, match="overlapping"):
        resolve_phi_rescale_bands(10, bands=[(2, 6), (5, 9)])


@skip_no_deps
def test_band_rescale_leaves_prior_exponent_invariant_and_applied_log_alpha_exact():
    from diffcmb.lensing import compute_sl_phi_np, sample_phi_band_rescale

    lmax = 8
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(101)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = np.geomspace(1e-6, 2e-8, lmax - 2)
    bands = ((2, 4), (4, 6), (6, 8))

    # Reject band (4, 6) selectively while allowing (2, 4) and (6, 8) to move,
    # exercising mixed accept/reject within a single sweep.
    L_arr, _ = _coord_L_and_weight(lmax)
    mid_mask = (L_arr >= 4) & (L_arr < 6)

    def neg_log_lik_fn(p):
        if not np.array_equal(p[mid_mask], phi[mid_mask]):
            return 1e300
        return 0.0

    res = sample_phi_band_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(102),
        proposal_scale=0.15,
        bands=bands,
    )

    assert not res.band_moves[1].accepted
    assert np.all(res.log_alpha[2:4] == 0.0)
    np.testing.assert_allclose(
        res.cl_phiphi[2:lmax],
        cl_full[2:lmax] * np.exp(2.0 * res.log_alpha),
        rtol=1e-14,
        atol=0.0,
    )

    S_old = compute_sl_phi_np(phi, lmax)
    S_new = compute_sl_phi_np(res.phi, lmax)
    for L in range(2, lmax):
        np.testing.assert_allclose(
            S_new[L] / res.cl_phiphi[L],
            S_old[L] / cl_full[L],
            rtol=1e-12,
        )


@skip_no_deps
@pytest.mark.parametrize("use_proper_prior", [False, True])
def test_band_rescale_each_substep_matches_brute_force_target(use_proper_prior):
    from diffcmb.lensing import sample_phi_band_rescale

    lmax = 8
    n_real, n_imag = _packed_sizes(lmax)
    rng = np.random.default_rng(201)
    phi = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.zeros(lmax)
    cl_full[2:] = np.geomspace(1e-6, 1e-8, lmax - 2)
    cl_fid = cl_full * np.linspace(0.6, 1.8, lmax)
    data = rng.normal(0.0, 1e-3, size=n_real + n_imag)
    nu = 30.0 if use_proper_prior else None
    bands = ((2, 4), (4, 6), (6, 8))

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / (1.2e-3 ** 2)

    res = sample_phi_band_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=neg_log_lik_fn,
        rng=np.random.default_rng(202),
        proposal_scale=0.25,
        prior_nu=nu,
        cl_phiphi_fid=cl_fid if use_proper_prior else None,
        bands=bands,
    )

    phi_before = phi
    cl_before = cl_full
    for bm in res.band_moves:
        if use_proper_prior:
            lp_old = _brute_force_log_target_proper(
                phi_before, cl_before, lmax, neg_log_lik_fn, nu, cl_fid
            )
            lp_new = _brute_force_log_target_proper(
                bm.phi_proposed, bm.cl_phiphi_proposed, lmax, neg_log_lik_fn, nu, cl_fid
            )
        else:
            lp_old = _brute_force_log_target(phi_before, cl_before, lmax, neg_log_lik_fn)
            lp_new = _brute_force_log_target(
                bm.phi_proposed, bm.cl_phiphi_proposed, lmax, neg_log_lik_fn
            )
        log_jac = sum((2 * L + 3) * bm.log_alpha[L - 2] for L in range(2, lmax))
        np.testing.assert_allclose(
            bm.log_accept_ratio, lp_new - lp_old + log_jac, rtol=1e-9, atol=1e-9
        )
        phi_before = bm.phi
        cl_before = bm.cl_phiphi


@skip_no_deps
def test_band_rescale_zero_scale_is_noop_and_leaves_rng_untouched():
    from diffcmb.lensing import sample_phi_band_rescale

    lmax = 7
    n_real, n_imag = _packed_sizes(lmax)
    phi = np.random.default_rng(301).normal(0.0, 1e-3, size=n_real + n_imag)
    cl_full = np.full(lmax, 1e-6)
    rng_a = np.random.default_rng(302)
    rng_b = np.random.default_rng(302)
    calls = []

    res = sample_phi_band_rescale(
        phi, cl_full, lmax,
        neg_log_lik_fn=lambda p: (calls.append(1) or 0.0),
        rng=rng_a,
        proposal_scale=0.0,
        bands=((2, 4), (4, 7)),
    )

    assert res.accepted and res.n_accepted == 2 and res.n_bands == 2
    assert len(calls) == 0
    assert rng_a.normal() == rng_b.normal()
    np.testing.assert_allclose(res.log_alpha, 0.0, atol=0.0)


@skip_no_deps
@pytest.mark.parametrize("use_proper_prior", [False, True])
def test_band_rescale_preserves_stationary_distribution_and_catches_prior_mutation(
    use_proper_prior,
):
    from scipy import stats

    from diffcmb.lensing import (
        sample_cl_phiphi_given_phi,
        sample_phi_band_rescale,
    )

    lmax = 7
    n_real, n_imag = _packed_sizes(lmax)
    n = n_real + n_imag
    L_arr, w_arr = _coord_L_and_weight(lmax)
    sigma = 3.0e-3 if use_proper_prior else 1.0e-3
    nu = 30.0 if use_proper_prior else None
    cl_fid = np.full(lmax, 1.0e-6)
    data = np.random.default_rng(401).normal(0.0, 1.0e-3, size=n)
    bands = ((2, 4), (4, 7))

    def neg_log_lik_fn(p):
        return 0.5 * float(np.sum((p - data) ** 2)) / sigma ** 2

    def draw_phi_given_cl(cl_full, rng):
        prec = 1.0 / sigma ** 2 + w_arr / cl_full[L_arr]
        mu = (data / sigma ** 2) / prec
        return rng.normal(mu, 1.0 / np.sqrt(prec))

    def run_chain(mode, seed, n_iter=8000):
        rng = np.random.default_rng(seed)
        cl_full = cl_fid.copy()
        phi = draw_phi_given_cl(cl_full, rng)
        b0_trace, b1_trace = [], []
        for it in range(n_iter):
            cl_full = cl_full.copy()
            cl_full[2:lmax] = np.exp(sample_cl_phiphi_given_phi(
                phi, lmax, rng,
                prior_nu=nu,
                cl_phiphi_fid=cl_fid if use_proper_prior else None,
            ))
            phi = draw_phi_given_cl(cl_full, rng)
            if mode == "band":
                res = sample_phi_band_rescale(
                    phi, cl_full, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.35,
                    prior_nu=nu,
                    cl_phiphi_fid=cl_fid if use_proper_prior else None,
                    bands=bands,
                )
                phi, cl_full = res.phi, res.cl_phiphi
            elif mode == "broken_missing_prior":
                res = sample_phi_band_rescale(
                    phi, cl_full, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.35,
                    prior_nu=None,
                    cl_phiphi_fid=None,
                    bands=bands,
                )
                phi, cl_full = res.phi, res.cl_phiphi
            if it >= 1000:
                b0_trace.append(float(np.mean(np.log(cl_full[2:4]))))
                b1_trace.append(float(np.mean(np.log(cl_full[4:7]))))
        return np.array(b0_trace), np.array(b1_trace)

    ref0, ref1 = run_chain("none", seed=500)
    tst0, tst1 = run_chain("band", seed=600)

    for label, ref_b, tst_b in (("band[2,4)", ref0, tst0), ("band[4,7)", ref1, tst1)):
        p = float(stats.ks_2samp(ref_b[::10], tst_b[::10]).pvalue)
        assert p > 0.01, (
            f"{label} stationary distribution shifted (prior={use_proper_prior}, "
            f"KS p={p:.4g}); ref={ref_b.mean():.4f}+/-{ref_b.std():.4f}, "
            f"tst={tst_b.mean():.4f}+/-{tst_b.std():.4f}"
        )
        np.testing.assert_allclose(tst_b.mean(), ref_b.mean(), atol=0.12)
        np.testing.assert_allclose(tst_b.std(), ref_b.std(), rtol=0.22)

    if use_proper_prior:
        bad0, bad1 = run_chain("broken_missing_prior", seed=700)
        p_bad = min(
            float(stats.ks_2samp(ref0[::10], bad0[::10]).pvalue),
            float(stats.ks_2samp(ref1[::10], bad1[::10]).pvalue),
        )
        assert p_bad < 1e-6, (
            f"mutation check failed to detect missing proper-prior term (KS p={p_bad:.4g})"
        )


@skip_no_deps
def test_band_rescale_drains_elevated_30_60_trap_much_faster_than_per_multipole():
    """Synthetic replay of the A_phi=1 [30,60) +1.7 log-power trap (job 12521601).

    When a masked sky couples adjacent multipoles inside [30, 60) while leaving
    the coherent band amplitude only weakly constrained by the data (prior-dominated
    at nu = 30), per-multipole proposals at scale = 0.03 propose opposite signs on
    neighboring L and barely move the band mean, whereas band-shared proposals
    step the entire [30, 60) band down coherently.
    """
    from diffcmb.lensing import (
        sample_cl_phiphi_given_phi,
        sample_phi_amplitude_rescale,
        sample_phi_band_rescale,
    )

    lmax = 64
    n_real, n_imag = _packed_sizes(lmax)
    rng_init = np.random.default_rng(801)
    L_arr, w_arr = _coord_L_and_weight(lmax)
    nu = 30.0
    cl_fid = np.full(lmax, 1.0e-6)
    cl_init = cl_fid.copy()
    cl_init[30:60] *= np.exp(1.7)

    # Draw an initial state trapped at +1.7 in [30, 60) and 0 elsewhere.
    std_per_coord = np.sqrt(cl_init[L_arr] / w_arr)
    phi_init = rng_init.normal(0.0, std_per_coord)

    # Masked-sky surrogate likelihood: strongly penalises changing L-to-L shape
    # ratios within [30, 60), while leaving a coherent band rescaling nearly free
    # in the likelihood (constrained by the nu=30 prior, as at A_phi=1).
    in_30_60 = (L_arr >= 30) & (L_arr < 60)
    u_init = phi_init[in_30_60] / np.linalg.norm(phi_init[in_30_60])

    def neg_log_lik_fn(p):
        v = p[in_30_60]
        norm_v = float(np.linalg.norm(v))
        if norm_v == 0.0:
            return 0.0
        # Penalise transverse (non-coherent) deformation of the [30,60) pattern.
        proj = float(np.dot(v, u_init))
        transverse_sq = max(0.0, norm_v ** 2 - proj ** 2)
        return 0.5 * transverse_sq / (1.5e-5 ** 2)

    def drain_after_sweeps(use_band, n_sweeps=250):
        rng = np.random.default_rng(802)
        phi = phi_init.copy()
        cl = cl_init.copy()
        for _ in range(n_sweeps):
            cl = cl.copy()
            cl[2:lmax] = np.exp(sample_cl_phiphi_given_phi(
                phi, lmax, rng, prior_nu=nu, cl_phiphi_fid=cl_fid
            ))
            if use_band:
                res = sample_phi_band_rescale(
                    phi, cl, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.15,
                    prior_nu=nu,
                    cl_phiphi_fid=cl_fid,
                )
            else:
                res = sample_phi_amplitude_rescale(
                    phi, cl, lmax,
                    neg_log_lik_fn=neg_log_lik_fn,
                    rng=rng,
                    proposal_scale=0.03,
                    prior_nu=nu,
                    cl_phiphi_fid=cl_fid,
                )
            phi, cl = res.phi, res.cl_phiphi
        return float(np.mean(np.log(cl[30:60] / cl_fid[30:60])))

    offset_multipole = drain_after_sweeps(use_band=False)
    offset_band = drain_after_sweeps(use_band=True)

    assert abs(offset_band) < 0.20, (
        f"band-shared move failed to drain +1.7 [30,60) trap in 250 sweeps "
        f"(residual offset={offset_band:+.3f})"
    )
    assert offset_multipole > 0.60, (
        f"expected per-multipole move to remain elevated under shape-coupled "
        f"likelihood, got {offset_multipole:+.3f}"
    )
