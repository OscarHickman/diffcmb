"""Cold review 2026-12-09, ROADMAP A1 (a) and A4: where does the strict phi [30,60) failure come from,
and how does the posterior mean's scatter compare with the QE's?

A1 (a). The strict ensemble fails SBC on the phi field power at 30 <= L < 60 (rank mean 0.626,
rank spread 0.225) while the flat-C_l^TT-prior ensemble passes on the SAME phi truths, and the
per-mode z there is calibrated (sd 1.02). Per sky and per ensemble this reads
  * u_phi: the truth's rank in the sampled phi field power of the bin (all draws);
  * z_S:   (S_true - posterior mean of S) / posterior sd of S for that field power;
  * R:     var(S) over the posterior / the sum of the per-mode variances of the terms of S
           (R > 1: the posterior moves the bin's mode powers together, as a shared amplitude would);
  * u_TT:  the truth's rank in the sampled bin-mean ln C_l^TT;
  * zbar_alm: the mean per-mode a_lm z in the bin;
  * ess_lowL: the median bulk ESS of the phi coordinates at L < 10 (to pick the skies for the
           several-chains-per-sky run, ROADMAP A3).
Then: corr(u_phi strict, u_phi flat) over the shared skies (a sky property, or an ensemble one?),
and corr(u_phi, u_TT) and corr(u_phi, zbar_alm) within each ensemble (coupling through Blocks 1-2?).
Candidates only; the a_lm-fixed SBC (A1 b) is the direct test.

A4. Per bin, the rms over skies and modes of (posterior-mean phi - true phi), divided by the
QE + prior scatter sqrt(1 / (1/N_L + 1/C_L^fid)), with N_L from the validated QE noise file. The QE's
own scatter about the truth is sqrt(N_L) (validate_qe_noise.py), so this is each estimator's scatter
about the truth, the comparison the cold review asks for (S1); figure 5 compares widths instead.

Usage: PYTHONPATH=diffcmb:scripts .venv/bin/python scripts/diagnostics/review_phi_bin_checks.py \
    --strict DIR --flat DIR --qe results/analysis/qe_noise_validation_exact_A3000_n30.npz --out FILE.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper"))
from fig_convergence import bulk_ess  # noqa: E402
from review_chain_checks import BINS, chain_files, packed_lm  # noqa: E402

SCATTER_BINS = BINS + ((20, 30), (30, 45), (45, 60))


def field_power_terms(samples, L, m, lmax, lo, hi):
    """Per draw, the bin's field power S (mean over L of S_L/(2L+1)) and its per-coordinate terms."""
    sel = (L >= lo) & (L < min(hi, lmax))
    nL = min(hi, lmax) - lo
    w = np.where(m[sel] == 0, 1.0, 2.0) / (2.0 * L[sel] + 1.0) / nL
    terms = w * samples[:, sel] ** 2
    return terms.sum(axis=1), terms


def sky_stats(d, L, m, lmax, lo, hi):
    """(u_phi, z_S, R, u_TT, zbar_alm, ess_lowL) for one chain and one bin."""
    n_lncl = lmax - 2
    S, terms = field_power_terms(d["phi_samples"], L, m, lmax, lo, hi)
    S_true, _ = field_power_terms(d["phi_true_packed"][None, :], L, m, lmax, lo, hi)
    S_true = S_true[0]
    u_phi = float(np.mean(S < S_true))
    z_S = float((S_true - S.mean()) / S.std(ddof=1))
    R = float(S.var(ddof=1) / terms.var(axis=0, ddof=1).sum())
    lncl = d["alm_samples"][:, lo - 2:min(hi, lmax) - 2].mean(axis=1)
    lncl_true = np.log(d["cl_true"][lo:min(hi, lmax)]).mean()
    u_tt = float(np.mean(lncl < lncl_true))
    sel = (L >= lo) & (L < min(hi, lmax))
    alm = d["alm_samples"][:, n_lncl:][:, sel]
    z_alm = (alm.mean(0) - d["alm_true_packed"][sel]) / alm.std(0, ddof=1)
    ess_low = float(np.median(bulk_ess(d["phi_samples"][:, L < 10])))
    return u_phi, z_S, R, u_tt, float(z_alm.mean()), ess_low


def posterior_mean_residual(d):
    """(posterior-mean phi - true phi) per packed coordinate."""
    return d["phi_samples"].mean(axis=0) - d["phi_true_packed"]


def collect(indir, lo, hi):
    """Per-sky A1 statistics and A4 residuals for one ensemble, keyed by realization."""
    stats, resid, fid = {}, [], None
    for f in chain_files(indir):
        d = np.load(f)
        lmax = int(d["lmax"])
        L, m, _ = packed_lm(lmax)
        r = int(d["realization"])
        stats[r] = sky_stats(d, L, m, lmax, lo, hi)
        resid.append(posterior_mean_residual(d))
        fid = np.asarray(d["cl_phiphi_fid"], float)
        print(f"  read {os.path.basename(f)}", flush=True)
    return lmax, stats, np.array(resid), fid


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def report_a1(name, stats):
    a = np.array(list(stats.values()))
    n = a.shape[0]
    print(f"\n  {name}: {n} skies")
    print(f"    mean u_phi {a[:, 0].mean():.3f} (sd {a[:, 0].std(ddof=1):.3f}; uniform 0.500, 0.289)")
    print(f"    z_S mean {a[:, 1].mean():+.3f}, sd {a[:, 1].std(ddof=1):.3f} (calibrated: 0, 1)")
    print(f"    R median {np.median(a[:, 2]):.2f} (1 = no shared amplitude in the posterior)")
    print(f"    corr(u_phi, u_TT) {corr(a[:, 0], a[:, 3]):+.3f}; corr(u_phi, zbar_alm) "
          f"{corr(a[:, 0], a[:, 4]):+.3f}  (|r| > {1.96 / np.sqrt(n - 3):.2f} is 2 sigma)")
    order = sorted(stats, key=lambda r: stats[r][5])[:8]
    print("    lowest phi L < 10 ESS: " + ", ".join(f"r{r:03d} {stats[r][5]:.0f}" for r in order))
    return a


def report_a4(name, resid, fid, nl, lmax):
    L, _, _ = packed_lm(lmax)
    ell = np.arange(lmax)
    qe_prior = np.full(lmax, np.nan)
    qe_prior[2:] = 1.0 / np.sqrt(1.0 / nl[2:lmax] + 1.0 / fid[2:lmax])
    n_L = np.maximum(np.bincount(L, minlength=lmax), 1)
    # packed coordinates carry C_L/2 (m > 0 real and imaginary parts) or C_L (m = 0); normalise
    # each coordinate by its own variance factor so the ratio is unit-free.
    _, m, _ = packed_lm(lmax)
    v = np.where(m == 0, 1.0, 0.5)
    ratio_coord = (resid ** 2).mean(axis=0) / (v * qe_prior[L] ** 2)
    ratio_L = np.sqrt(np.bincount(L, weights=ratio_coord, minlength=lmax) / n_L)
    print(f"\n  {name}: rms(posterior mean - truth) / QE+prior scatter, per bin")
    out = {}
    for lo, hi in SCATTER_BINS:
        sel = (ell >= lo) & (ell < min(hi, lmax))
        val = float(np.sqrt(np.mean(ratio_L[sel] ** 2)))
        out[(lo, hi)] = val
        print(f"    [{lo:2d},{min(hi, lmax):2d})  {val:.3f}")
    return ratio_L, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strict", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--qe", required=True)
    p.add_argument("--bin", type=int, nargs=2, default=(30, 60))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    lo, hi = a.bin
    qe = np.load(a.qe)
    nl = np.asarray(qe["nl_qe"], float)
    saved = {}
    per = {}
    for name, indir in (("strict", a.strict), ("flat", a.flat)):
        print(f"\n=== {name}: {indir}")
        lmax, stats, resid, fid = collect(indir, lo, hi)
        if not np.isclose(float(qe["phi_amplitude"]), 3000.0) or nl.size < lmax:
            raise SystemExit(f"{a.qe}: not the A_phi = 3000 QE noise for lmax {lmax}")
        per[name] = stats
        report_a1(name, stats)
        ratio_L, binned = report_a4(name, resid, fid, nl, lmax)
        saved[f"{name}_realizations"] = np.array(sorted(stats))
        saved[f"{name}_a1"] = np.array([stats[r] for r in sorted(stats)])
        saved[f"{name}_scatter_ratio_L"] = ratio_L
        saved[f"{name}_scatter_bins"] = np.array([binned[b] for b in SCATTER_BINS])
    shared = sorted(set(per["strict"]) & set(per["flat"]))
    us = np.array([per["strict"][r][0] for r in shared])
    uf = np.array([per["flat"][r][0] for r in shared])
    print(f"\n  shared skies {len(shared)}: corr(u_phi strict, u_phi flat) {corr(us, uf):+.3f}; "
          f"mean difference {np.mean(us - uf):+.3f} ± {np.std(us - uf, ddof=1) / np.sqrt(len(shared)):.3f}")
    print("  (a high correlation means the offset follows the skies; a mean difference with low "
          "correlation means it follows the ensemble's C_l^TT prior)")
    np.savez(a.out, bin=np.array(a.bin), scatter_bins=np.array(SCATTER_BINS),
             a1_columns=np.array(["u_phi", "z_S", "R", "u_TT", "zbar_alm", "ess_lowL"]), **saved)
    print(f"\nwrote {a.out}")
    print("VERDICT: review_phi_bin_checks ran")


if __name__ == "__main__":
    main()
