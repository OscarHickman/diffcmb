"""Paper figure 3 -- what joint sampling buys: per-mode uncertainty on phi.

This is the paper's one *positive* argument for sampling jointly (figure 4's
joint posterior is an honest null, and figure 2 is validation). It answers the
referee question "why not just run a quadratic estimator?" with a per-multipole
comparison of the uncertainty each method actually assigns to phi.

TWO panels:

  (a) phi_uncertainty_vs_L.pdf -- three curves against L:
        * the joint sampler's posterior standard deviation on phi_LM,
          measured from the chains (marginalised over C_l AND C_L^phiphi);
        * sqrt(N_L^phiphi), the quadratic estimator's reconstruction noise,
          from diffcmb.qe;
        * sqrt(C_L^phiphi), the prior/signal level, for scale.
  (b) phi_uncertainty_ratio.pdf -- the ratio of the two, which is the number
      the text quotes: how much tighter (or looser) the joint posterior is per
      mode, and where in L that advantage lives.

WHAT THE COMPARISON IS, AND WHAT IT IS NOT. The QE is a marginal point
estimator: N_L is the variance of its reconstruction, computed with the
spectra held FIXED at their fiducial values. The joint sampler reports a
posterior width that has been marginalised over the unknown C_l^TT and
C_L^phiphi. They are therefore NOT the same quantity, and the figure must not
be captioned as "our error bar is smaller than theirs". What it shows is the
uncertainty each approach actually delivers to a downstream user, which is the
comparison a reader cares about -- and the joint number is the conservative
one, since it carries extra marginalisation the QE number does not.

The posterior width is the width about the posterior MEAN, not the scatter
about the truth; at the low-L end the phi block's known mixing limitation
(achievements.md) means the measured width there is a lower bound on the true
posterior width, so those bins are marked and excluded from the quoted range,
exactly as figure 2 excludes its unequilibrated bins.

THE QE CURVE IS VALIDATED, NOT ASSUMED. plots/STORY.md's standing instruction
is that this curve may not be fabricated. diffcmb/qe.py derives it from first
principles (derivation in its docstring) and scripts/calibration/validate_qe_noise.py
validates it by Monte Carlo against the estimator's own definition: the
measured variance of the normalised estimator on unlensed skies matches N_L to
better than 1% in every L bin (job 12015546). That script's docstring records
an earlier, INVALID design that compared N_L against the fixed-alm Fisher
curvature -- a different quantity, off by ~130x -- so do not revive it. This
figure refuses to build unless the validation artifact is present and records
a pass.

The same validation measures the estimator's RESPONSE at 0.88 (median), i.e.
the QE recovers ~12% less than the input phi at this configuration, falling to
0.57 in [60,64) where the band limit truncates the l1,l2 sum. That is a
property of the estimator, not of N_L (the noise test is independent and
passes at the 1% level), but it means the QE curve here should be read as the
noise of an estimator that is itself slightly low-biased near the band edge.
The caption says so.

Usage:
  PYTHONPATH=diffcmb .venv/bin/python scripts/paper/fig3_uncertainty_propagation.py \
      --indir results/analysis/ens_exact_l64_A3000_n30 \
      --validation results/analysis/qe_noise_validation.npz \
      --outdir /cosma/apps/durham/dc-hick2/papers/7_DiffCMB/plots/figure5
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_style as ps  # noqa: E402

ps.apply()  # installs Agg + paper rcParams before pyplot is touched
import matplotlib.pyplot as plt  # noqa: E402

from diffcmb.alm_utils import packed_length  # noqa: E402

# phi does not equilibrate at the very lowest L (achievements.md); the measured
# width there is a lower bound on the true posterior width, not a measurement.
# UNRELIABLE_L_MAX is the floor; the edge actually used is measured from the
# chains (phi_equilibrated_from): the lowest L above which the median per-chain
# bulk ESS of phi_LM stays at or above the rank draws of figure 3 (3600/50 = 72),
# the same line the convergence appendix draws. Until 2026-11-04 this was a
# fixed L = 10, while the convergence panel shows phi ESS below that line up to
# L ~ 17, so the first ratio bin sat in poorly-mixed multipoles.
UNRELIABLE_L_MAX = 10
MIN_BIN_MULTIPOLES = 5      # a bin cut down by the edge to fewer L than this is dropped

# Reporting bins, matched to the coverage ensemble's so figure, chains and
# validation all speak about the same L ranges.
L_BINS = [(10, 20), (20, 30), (30, 45), (45, 64)]


def chain_files(indir):
    files = sorted(f for f in glob.glob(os.path.join(indir, "chain_r*.npz"))
                   if not f.endswith("_ckpt.npz"))
    if not files:
        raise SystemExit(f"no chains in {indir}")
    return files


def posterior_sigma_per_L(files, thin):
    """Posterior power per mode of phi at each L, in the SAME units as C_L/N_L.

    THE CONVENTION MATTERS HERE. The packed vector is not a set of independent
    unit-variance coordinates: lensing.compute_sl_phi_np weights m=0 by 1 and
    m>0 by 2, so a field with spectrum C_L has packed-coordinate variance C_L
    at m=0 but C_L/2 at m>0. Averaging raw packed variances would therefore
    produce a number that is neither C_L nor N_L but an L-dependent blend of
    the two -- and would look like a real L-trend in the figure.

    Instead the deviation of each sample from its chain's posterior mean is
    pushed through compute_sl_phi_np and divided by (2L+1). For a field with
    spectrum C_L that quantity has expectation exactly C_L, so the result is
    directly comparable to sqrt(N_L) and sqrt(C_L^phiphi).

    Chains are combined in variance (the additive quantity), not in std.
    """
    from diffcmb.lensing import compute_sl_phi_np

    per_chain = []
    var_acc, n_chain, lmax_seen = None, 0, None
    for f in files:
        d = np.load(f, allow_pickle=True)
        lmax = int(d["lmax"])
        if d["phi_true_packed"].shape[0] != packed_length(lmax):
            raise SystemExit(
                f"{os.path.basename(f)}: phi vector is "
                f"{d['phi_true_packed'].shape[0]} long, packed_length({lmax}) "
                f"is {packed_length(lmax)} -- pre-2026-09-06 packing, a "
                "different model. Use the packingv2 ensemble.")

        phi = d["phi_samples"][::thin]
        dev = phi - phi.mean(axis=0, keepdims=True)
        S = np.mean([compute_sl_phi_np(dev[i], lmax) for i in range(dev.shape[0])],
                    axis=0)
        # Unbiased for the mean subtraction: dev has n-1 dof, not n.
        S = S * dev.shape[0] / max(dev.shape[0] - 1, 1)

        if var_acc is None:
            lmax_seen = lmax
            var_acc = np.zeros(lmax)
        elif lmax != lmax_seen:
            raise SystemExit("chains disagree on lmax")
        L = np.arange(lmax, dtype=np.float64)
        var_acc += S / (2.0 * L + 1.0)
        per_chain.append(S / (2.0 * L + 1.0))
        n_chain += 1

    return np.sqrt(var_acc / n_chain), lmax_seen, np.asarray(per_chain)


def phi_equilibrated_from(files, min_ess, floor=UNRELIABLE_L_MAX):
    """Lowest L from which the median (over chains) phi_LM bulk ESS stays >= min_ess."""
    from fig_convergence import bulk_ess, per_multipole_median

    from diffcmb.lensing import _packed_coord_multipole

    per_chain = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        lmax = int(d["lmax"])
        ells = np.arange(2, lmax)
        per_chain.append(per_multipole_median(bulk_ess(d["phi_samples"]),
                                              _packed_coord_multipole(lmax), ells))
    med = np.median(np.asarray(per_chain), axis=0)
    ok = med >= min_ess
    # last multipole that fails, +1; every L above it passes
    bad = np.nonzero(~ok)[0]
    edge = int(ells[bad[-1]] + 1) if bad.size else int(ells[0])
    return max(floor, edge), ells, med


def _meta(d, key, default):
    return d[key].item() if key in d.files else default


def load_validated_qe(validation_npz, lmax, nside, noisesig, chain=None):
    """N_L from the validation artifact, so the figure and the check agree.

    Reading N_L back out of the validation run's own output (rather than
    recomputing it here) guarantees the curve in the figure is literally the
    curve that passed the cross-check.
    """
    if not os.path.exists(validation_npz):
        raise SystemExit(
            f"missing {validation_npz}.\\nThe QE noise curve may not appear in a "
            "figure until it has been validated against the forward model's own "
            "curvature -- run scripts/slurm/submit_validate_qe_noise.slurm first. See "
            "plots/STORY.md.")
    v = np.load(validation_npz)
    if not bool(v["passed"]):
        raise SystemExit(
            f"{validation_npz} records a FAILED validation -- the QE curve must "
            "not be plotted. Fix qe.py or the test, re-run the validation, and "
            "only then rebuild this figure.")
    # N_L depends on lmax, nside AND the noise level; a validation run at one
    # configuration says nothing about another. Checked rather than assumed,
    # for the same reason every script here checks packing width: a silently
    # mismatched N_L would put a wrong curve in a figure with no visible
    # symptom.
    got = (int(v["lmax"]), int(v["nside"]), float(v["noisesig"]),
           float(_meta(v, "phi_amplitude", 1.0)), str(_meta(v, "fiducial", "legacy")),
           str(_meta(v, "lensing_operator", "bilinear")))
    want = (int(lmax), int(nside), float(noisesig),
            float(_meta(chain, "phi_amplitude", 1.0)) if chain is not None else got[3],
            str(_meta(chain, "fiducial", "legacy")) if chain is not None else got[4],
            str(_meta(chain, "lensing_operator", "bilinear")) if chain is not None else got[5])
    if got != want:
        raise SystemExit(
            f"{validation_npz} was validated at (lmax, nside, noisesig, A_phi, "
            f"fiducial, operator)={got}, "
            f"but the chains are {want}. N_L is configuration-specific -- "
            "re-run scripts/slurm/submit_validate_qe_noise.slurm with matching "
            "arguments rather than reusing this curve.")

    noise = float(v["median_ratio"])
    resp = float(v["median_response"])
    print(f"QE validation PASSED: noise ratio {noise:.3f}, response {resp:.3f} "
          f"({int(v['n_sims'])} sims)")
    return v["nl_qe"], noise, resp


def plot_curves(L, sigma_post, nl_qe, cl_pp, outpath, l_eq=UNRELIABLE_L_MAX):
    """Everything normalised to the PRIOR width, sqrt(C_L^phiphi).

    Normalising is what makes the panel readable and the comparison fair. In
    absolute units all three curves fall by orders of magnitude across L and
    the differences that matter are invisible; against the prior, the y axis
    becomes "what fraction of the prior uncertainty survives", and 1.0 is the
    meaningful reference -- a method that learned nothing about phi.

    The QE cannot be compared to the posterior raw, because the posterior
    carries a prior and the QE does not. The like-for-like curve is the QE
    COMBINED with the same prior, 1/sigma^2 = 1/C_L + 1/N_L, which is the
    tightest a QE user could honestly report. Raw sqrt(N_L)/sqrt(C_L) is drawn
    too, to show how little the QE alone constrains phi at this configuration.
    """
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    good = (L >= l_eq) & (cl_pp > 0) & np.isfinite(nl_qe)
    low = (L >= 2) & (L < l_eq) & (cl_pp > 0) & np.isfinite(nl_qe)

    prior = np.sqrt(np.where(cl_pp > 0, cl_pp, np.nan))
    comb = np.sqrt(1.0 / (1.0 / np.where(cl_pp > 0, cl_pp, np.nan)
                          + 1.0 / np.where(nl_qe > 0, nl_qe, np.nan)))

    ax.axhline(1.0, color=ps.COL_NULL, lw=1.0, ls="-", zorder=0)
    ax.plot(L[good], (comb / prior)[good], "--", color=ps.COL_QE,
            label=r"QE $\oplus$ prior")
    ax.plot(L[good], (sigma_post / prior)[good], "-", color=ps.COL_AWARE,
            label="joint posterior")
    ax.plot(L[low], (sigma_post / prior)[low], ":", color=ps.COL_AWARE,
            alpha=0.5)
    ax.plot(L[low], (comb / prior)[low], ":", color=ps.COL_QE, alpha=0.5)
    ax.axvspan(2, l_eq, color=ps.COL_NULL, alpha=0.30, lw=0)
    ax.set_xlabel(r"multipole $L$")
    ax.set_ylabel(r"width / prior width $\sqrt{C_L^{\phi\phi}}$")
    ax.legend(loc="lower right")
    ps.save(fig, outpath)


def plot_ratio(L, sigma_post, nl_qe, cl_pp, per_chain_var, outpath, l_eq=UNRELIABLE_L_MAX,
               scatter_npz=None):
    """Joint posterior width divided by the QE-plus-prior width, BINNED.

    Below 1 means the joint sampler extracts more about phi than the quadratic
    estimator does, at the same prior -- the figure's claim. Above 1 at high L
    is expected and is not a failure: Block 4 marginalises over an UNKNOWN
    C_L^phiphi, so where the data say nothing the posterior is slightly wider
    than a fixed-prior calculation. That extra width is honesty about the
    spectrum, not lost information.

    Binned with an error bar, because the per-L estimate from 24 chains x ~60
    draws scatters by several percent and an unbinned curve invites the reader
    to over-read individual multipoles. The error bar is the standard error
    ACROSS CHAINS (chains are the independent unit here, not sweeps -- the same
    reasoning plot_joint_cl_clpp_posterior.py applies to its bootstrap), so it
    covers realization scatter rather than just within-chain Monte Carlo noise.
    """
    comb = np.sqrt(1.0 / (1.0 / np.where(cl_pp > 0, cl_pp, np.nan)
                          + 1.0 / np.where(nl_qe > 0, nl_qe, np.nan)))

    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    ax.axhline(1.0, color=ps.COL_TRUTH, lw=0.8, ls="--")

    centres, vals, errs = [], [], []
    for lo, hi in L_BINS:
        sel = ((L >= max(lo, l_eq)) & (L < hi) & (cl_pp > 0)
               & (nl_qe > 0) & np.isfinite(nl_qe))
        if np.sum(sel) < MIN_BIN_MULTIPOLES:
            continue
        # Per chain: bin-averaged posterior variance -> width -> ratio.
        r_chain = np.array([np.sqrt(pc[sel].mean()) / comb[sel].mean()
                            for pc in per_chain_var])
        centres.append(0.5 * (max(lo, l_eq) + hi))
        vals.append(r_chain.mean())
        errs.append(r_chain.std(ddof=1) / np.sqrt(r_chain.size))

    ax.errorbar(centres, vals, yerr=errs, fmt="o-", color=ps.COL_AWARE,
                ms=3.4, capsize=2, lw=1.2,
                elinewidth=0.8, capthick=0.8, label="posterior width")
    if scatter_npz is not None and os.path.exists(scatter_npz):
        sc = np.load(scatter_npz)
        if "flat_scatter_ratio_L" in sc.files:
            rl = np.asarray(sc["flat_scatter_ratio_L"], float)
            s_c, s_v = [], []
            for lo, hi in L_BINS:
                sel = (L >= max(lo, l_eq)) & (L < min(hi, rl.size))
                if np.sum(sel) >= MIN_BIN_MULTIPOLES:
                    s_c.append(0.5 * (max(lo, l_eq) + hi))
                    s_v.append(float(np.sqrt(np.mean(rl[sel] ** 2))))
            if s_v:
                ax.plot(s_c, s_v, "s--", color=ps.COL_QE, ms=3.2, lw=1.0,
                        label="rms($\\langle\\phi\\rangle-\\phi_{\\rm true}$)")
                ax.legend(loc="upper left", fontsize=6.5)
    ax.axvspan(2, l_eq, color=ps.COL_NULL, alpha=0.30, lw=0)
    ax.set_xlim(0, L[-1] + 2)
    ax.set_xlabel(r"multipole $L$")
    ax.set_ylabel("joint posterior / (QE " r"$\oplus$" " prior)")
    if vals:
        ps.stat_box(ax, rf"$L\sim{centres[0]:.0f}$: ${vals[0]:.3f}\pm{errs[0]:.3f}$",
                    loc="lower right")      # upper left sits on the dashed 1.0 line
    ps.save(fig, outpath)
    for c, v, e in zip(centres, vals, errs):
        print(f"    L~{c:5.1f}   ratio {v:.3f} +/- {e:.3f}")
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--indir",
        default="results/analysis/ens_exact_l64_A3000_n30")
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--min_ess", type=float, default=72.0,
                    help="phi_LM bulk ESS per chain below which a multipole is shaded as "
                         "not equilibrated (default: figure 3's 72 rank draws, 3600/50)")
    ap.add_argument("--noisesig", type=float, default=None,
                    help="per-pixel noise sigma; read from the chains when they "
                         "record it (checked against the QE validation run)")
    ap.add_argument("--validation",
                    default="results/analysis/qe_noise_validation_exact_A3000_n30.npz")
    ap.add_argument("--scatter_npz",
                    default="results/analysis/review_20261209/phi_bin_checks.npz",
                    help="Optional phi_bin_checks.npz to overlay empirical truth-scatter ratio.")
    ap.add_argument(
        "--outdir",
        # paper renumbered 2026-10-26 (was figure3)
        default="/cosma/apps/durham/dc-hick2/papers/7_DiffCMB/plots/figure5")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    files = chain_files(args.indir)
    sigma_post, lmax, per_chain_var = posterior_sigma_per_L(files, args.thin)
    print(f"{len(files)} chains, lmax={lmax}, thin={args.thin}")

    d0 = np.load(files[0], allow_pickle=True)
    noisesig = (float(d0["noisesig"]) if "noisesig" in d0.files
                else (args.noisesig if args.noisesig is not None else 1.0))
    nl_qe, _noise, _resp = load_validated_qe(
        args.validation, lmax, int(d0["nside"]), noisesig, chain=d0)
    cl_pp = np.asarray(d0["cl_phiphi_fid"], dtype=np.float64)[:lmax]
    nl_qe = np.asarray(nl_qe, dtype=np.float64)[:lmax]
    L = np.arange(lmax)

    l_eq, _ells, med_ess = phi_equilibrated_from(files, args.min_ess)
    print(f"  phi equilibrated from L = {l_eq} (median phi_LM bulk ESS >= {args.min_ess:g} "
          f"above it; ESS at L = 2 / 10 / {l_eq}: {med_ess[0]:.0f} / "
          f"{med_ess[8] if len(med_ess) > 8 else float('nan'):.0f} / "
          f"{med_ess[min(l_eq - 2, len(med_ess) - 1)]:.0f}); widths below are lower bounds")
    plot_curves(L, sigma_post, nl_qe, cl_pp,
                os.path.join(args.outdir, "phi_uncertainty_vs_L.pdf"), l_eq=l_eq)
    plot_ratio(L, sigma_post, nl_qe, cl_pp, per_chain_var,
               os.path.join(args.outdir, "phi_uncertainty_ratio.pdf"), l_eq=l_eq,
               scatter_npz=args.scatter_npz)


if __name__ == "__main__":
    main()
