"""First-order yardstick for the (C_l^TT, C_L^phiphi) posterior coupling (ROADMAP Step 1.6, 2).

Figure 6 / Fig. A2c score the per-sky posterior correlation of bin-mean ln C_l^TT with bin-mean
ln C_L^phiphi: +0.019 +- 0.003 for the field-level reference, +0.125 +- 0.002 for the spectra-only
learned posterior, in C_l^TT[30,60) x C_L^phiphi[30,60). This script asks what a posterior that
sees only the lensed power would give.

1. Response. With the production geodesic operator (`lens_on_grid` of
   lensing_regime_amplified.py: the truncated model the chains sample, unlensed T stopping at
   l = lmax - 1), scale the phi modes of one L bin by sqrt(1 +- eps) and measure
   R[b, b'] = d ln Ctilde_b / d ln C_L^phiphi[b'] on the in-band lensed power, with common
   random numbers (the same T and phi draws for +eps and -eps).
2. Widths. sigma(ln C_l^TT bin mean) and sigma(ln C_L^phiphi bin mean) are the reference
   posterior's own: per-sky sd over draws, median over the skies read.
3. Spectrum-level forecast. If the data fixed only the lensed power in each bin, ln C^TT_b would
   move against ln C^phiphi_b' along ln Ctilde_b = const, so the posterior correlation is
   r_spec[b, b'] ~ -R[b, b'] sigma_pp[b'] / sigma_TT[b] (first order, one degeneracy direction,
   widths taken from the reference posterior: an approximation, not a fit).

A field-level posterior also sees the phi realization through the map, which removes most of this
degeneracy; the reference's +0.019 against r_spec measures how much.

Usage (login node: a few minutes on 4 threads; reads n_sky chain files once):
  PYTHONPATH=diffcmb python scripts/diagnostics/coupling_forecast.py \
      --chains results/analysis/ens_exact_l64_A3000_n30_nu30_strict \
      --out results/analysis/review_20261209/coupling_forecast.npz
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import healpy as hp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/
import _paths  # noqa: E402,F401
from lensing_regime_amplified import lens_on_grid  # noqa: E402

from diffcmb.lensing import _alm_hp_to_packed  # noqa: E402

BINS = ((2, 10), (10, 30), (30, 60), (60, 64))


def bin_of_hp_alm(lmax_hp):
    """Per healpy alm index, its ell."""
    ell, _ = hp.Alm.getlm(lmax_hp)
    return ell


def response(cl_tt, cl_pp, lmax, n_real, eps, nside_hi, nthreads, seed):
    """R[b, b'] = d ln Ctilde_b / d ln C_L^phiphi[b'], truncated model, common random numbers."""
    lh = lmax - 1
    ell_phi = bin_of_hp_alm(lh)
    cl_pp_band = np.zeros(lmax)
    cl_pp_band[2:] = cl_pp[2:lmax]
    nb = len(BINS)
    sums = {(j, s): np.zeros(lmax) for j in range(nb) for s in (+1, -1)}
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        np.random.seed(int(rng.integers(2**31)))
        alm_T = hp.synalm(cl_tt[: lh + 1], lmax=lh, new=True)
        phi_hp = hp.synalm(cl_pp_band, lmax=lh, new=True)
        for j, (lo, hi) in enumerate(BINS):
            sel = (ell_phi >= lo) & (ell_phi < min(hi, lmax))
            for s in (+1, -1):
                ph = phi_hp.copy()
                ph[sel] *= np.sqrt(1.0 + s * eps)
                lensed = lens_on_grid(alm_T, lh, _alm_hp_to_packed(ph, lmax), lmax, nside_hi,
                                      nthreads)
                sums[(j, s)] += hp.anafast(lensed, lmax=lh, iter=3)
        print(f"  realization {i + 1}/{n_real}", flush=True)
    R = np.zeros((nb, nb))
    dln = np.log(1.0 + eps) - np.log(1.0 - eps)
    for b, (lo, hi) in enumerate(BINS):
        ell = np.arange(lo, min(hi, lmax))
        for j in range(nb):
            # bin-mean ln Ctilde, matching the scored statistic (bin-mean ln C)
            up = np.mean(np.log(sums[(j, +1)][ell]))
            dn = np.mean(np.log(sums[(j, -1)][ell]))
            R[b, j] = (up - dn) / dln
    return R


def posterior_widths(chain_dir, n_sky, lmax):
    """Median over skies of the per-sky posterior sd of bin-mean ln C (TT and phiphi)."""
    files = sorted(f for f in glob.glob(os.path.join(chain_dir, "chain_r*.npz"))
                   if not f.endswith("_ckpt.npz"))[:n_sky]
    if not files:
        raise SystemExit(f"no chains in {chain_dir}")
    n_lncl = lmax - 2
    s_tt, s_pp, r_ref = [], [], []
    for f in files:
        d = np.load(f)
        lncl_tt = d["alm_samples"][:, :n_lncl]
        lncl_pp = d["cl_phiphi_samples"][:, :n_lncl]  # already ln C_L
        tt = np.stack([lncl_tt[:, lo - 2:min(hi, lmax) - 2].mean(1) for lo, hi in BINS], 1)
        pp = np.stack([lncl_pp[:, lo - 2:min(hi, lmax) - 2].mean(1) for lo, hi in BINS], 1)
        s_tt.append(tt.std(0, ddof=1))
        s_pp.append(pp.std(0, ddof=1))
        r_ref.append(np.corrcoef(tt.T, pp.T)[:len(BINS), len(BINS):])
        print(f"  read {os.path.basename(f)}", flush=True)
    return (np.median(s_tt, 0), np.median(s_pp, 0), np.mean(r_ref, 0),
            np.std(r_ref, 0, ddof=1) / np.sqrt(len(files)), len(files))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chains", required=True, help="ensemble directory (chain_rNNN.npz)")
    p.add_argument("--n_sky", type=int, default=12, help="chains read for the widths")
    p.add_argument("--n_real", type=int, default=16)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--nside_hi", type=int, default=256)
    p.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.chains, "chain_r*.npz")))
    d0 = np.load(files[0])
    lmax = int(d0["lmax"])
    amp = float(d0["phi_amplitude"]) if "phi_amplitude" in d0.files else 1.0
    cl_tt = np.asarray(d0["cl_tt_fid"], float)
    cl_pp = np.asarray(d0["cl_phiphi_fid"], float)
    print(f"lmax {lmax}; fiducial spectra from {os.path.basename(files[0])} "
          f"(phi_amplitude in file: {amp:g}; cl_phiphi_fid used as stored)")

    s_tt, s_pp, r_ref, r_ref_se, n = posterior_widths(a.chains, a.n_sky, lmax)
    R = response(cl_tt, cl_pp, lmax, a.n_real, a.eps, a.nside_hi, a.nthreads, a.seed)
    r_spec = -R * s_pp[None, :] / s_tt[:, None]

    lab = [f"[{lo},{min(hi, lmax)})" for lo, hi in BINS]
    print("\nResponse R = d ln Ctilde_TT[row] / d ln C_L^phiphi[col] (truncated model)")
    for b in range(len(BINS)):
        print(f"  TT{lab[b]:8s} " + "  ".join(f"{R[b, j]:+.4f}" for j in range(len(BINS))))
    print(f"\nReference posterior widths ({n} skies, median per-sky sd of bin-mean ln C)")
    print("  sigma_TT " + "  ".join(f"{x:.4f}" for x in s_tt))
    print("  sigma_pp " + "  ".join(f"{x:.4f}" for x in s_pp))
    print("\nSpectrum-level forecast r_spec = -R sigma_pp / sigma_TT  |  reference r (same skies)")
    for b in range(len(BINS)):
        print(f"  TT{lab[b]:8s} " + "  ".join(f"{r_spec[b, j]:+.3f}" for j in range(len(BINS)))
              + "   |  " + "  ".join(f"{r_ref[b, j]:+.3f}±{r_ref_se[b, j]:.3f}"
                                    for j in range(len(BINS))))
    i = 2
    print(f"\nC_l^TT[30,60) x C_L^phiphi[30,60): r_spec {r_spec[i, i]:+.3f}; reference "
          f"{r_ref[i, i]:+.3f} ± {r_ref_se[i, i]:.3f} on these {n} skies "
          "(48-sky scores: reference +0.019 ± 0.003, learned +0.125 ± 0.002)")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        np.savez(a.out, bins=np.array(BINS), R=R, sigma_tt=s_tt, sigma_pp=s_pp, r_spec=r_spec,
                 r_ref=r_ref, r_ref_se=r_ref_se, n_sky=n, eps=a.eps, n_real=a.n_real,
                 seed=a.seed)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
