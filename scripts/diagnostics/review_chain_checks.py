"""Chain-level checks asked for by the cold review of 2026-12-09 (papers/7_DiffCMB/reviews/).

Reads each chain once (the ensembles live on /cosma5: read once, work in memory).

F2  Per-mode z = (posterior mean - truth) / posterior sd for phi_LM and a_lm, by
    multipole bin. sd(z) ~ 1 for a calibrated per-mode posterior; > 1 means too
    narrow (which would inflate figure 5's gain over QE + prior), < 1 too wide.
    Figure 2 quotes sd(z) = 1.03 pooled over all L; this splits it by bin.
W9  The phi residual by m: m = 0 against m != 0, and the per-mode mean z
    stacked over skies. A pole-handling error in the geodesic remap would show
    as a coherent m = 0 residual, i.e. a stacked mean z far from 0 at m = 0.
S2  Correlation of binned C_l^TT with (a) binned C_L^phiphi (figure 6's pair)
    and (b) the sampled phi field power S_L / (2L + 1), the quantity C_l^TT
    actually couples to through the data. Each is read against two nulls:
    `iid`, figure 6's within-chain shuffle at a thinning (treats draws as
    independent), and `shift`, a circular shift of one series per chain over
    all draws, which keeps both series' autocorrelation.

Usage (SLURM: scripts/slurm/submit_review_checks.slurm):
  PYTHONPATH=diffcmb python scripts/diagnostics/review_chain_checks.py \
      --indir results/analysis/ens_exact_l64_A3000_n30_nu30_long \
      --out results/analysis/review_20261209/chain_checks_long.npz
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/
import _paths  # noqa: E402,F401
from scipy import stats  # noqa: E402

BINS = ((2, 10), (10, 30), (30, 60), (60, 64))


def packed_lm(lmax):
    """(L, m, is_real) per coordinate of the packed alm/phi vector (alm_utils layout)."""
    L_re = [L for L in range(2, lmax) for m in range(L + 1)]
    m_re = [m for L in range(2, lmax) for m in range(L + 1)]
    L_im = [L for L in range(2, lmax) for m in range(1, L + 1)]
    m_im = [m for L in range(2, lmax) for m in range(1, L + 1)]
    L = np.array(L_re + L_im, dtype=np.int64)
    m = np.array(m_re + m_im, dtype=np.int64)
    is_real = np.r_[np.ones(len(L_re), bool), np.zeros(len(L_im), bool)]
    return L, m, is_real


def mode_z(samples, truth):
    """Per-coordinate (posterior mean - truth) / posterior sd."""
    mu = samples.mean(axis=0)
    sd = samples.std(axis=0, ddof=1)
    return (mu - truth) / np.where(sd > 0, sd, np.inf)


def field_power_bins(samples, L, m, lmax):
    """Sampled field power S_L / (2L + 1) per draw, averaged over each bin's multipoles."""
    w = np.where(m == 0, 1.0, 2.0)
    S = np.zeros((samples.shape[0], lmax))
    np.add.at(S.T, L, (w * samples**2).T)
    ell = np.arange(lmax)
    S = S / np.maximum(2.0 * ell + 1.0, 1.0)
    return np.column_stack([S[:, lo:min(hi, lmax)].mean(axis=1) for lo, hi in BINS])


def spectrum_bins(log_spec, lmax):
    """Binned exp(log spectrum) per draw; log_spec columns are L = 2..lmax-1."""
    c = np.exp(log_spec)
    return np.column_stack([c[:, lo - 2:min(hi, lmax) - 2].mean(axis=1) for lo, hi in BINS])


def _std(a):
    s = a.std(axis=0, ddof=1)
    return (a - a.mean(axis=0)) / np.where(s > 0, s, 1.0)


def pooled_corr(xs, ys):
    x = np.concatenate([_std(a) for a in xs])
    y = np.concatenate([_std(b) for b in ys])
    return (x.T @ y) / (x.shape[0] - 1)


def null_abs95(xs, ys, n_rep, rng, mode, thin=1):
    """95th percentile of |r| per cell under `iid` (shuffle) or `shift` (circular shift)."""
    xs = [a[::thin] for a in xs]
    ys = [b[::thin] for b in ys]
    reps = np.empty((n_rep, xs[0].shape[1], ys[0].shape[1]))
    for r in range(n_rep):
        moved = []
        for b in ys:
            n = b.shape[0]
            if mode == "iid":
                moved.append(b[rng.permutation(n)])
            else:
                moved.append(np.roll(b, int(rng.integers(n // 4, 3 * n // 4 + 1)), axis=0))
        reps[r] = pooled_corr(xs, moved)
    return np.percentile(np.abs(reps), 95, axis=0)


def chain_files(indir):
    files = sorted(f for f in glob.glob(os.path.join(indir, "chain_r*.npz"))
                   if not f.endswith("_ckpt.npz"))
    if not files:
        raise SystemExit(f"no chains in {indir}")
    return files


def collect(files):
    """One pass over the chains: per-mode z for phi and a_lm, and the S2 series."""
    out = {"z_phi": [], "z_alm": [], "cltt": [], "clpp": [], "sphi": []}
    lmax = None
    for f in files:
        d = np.load(f)
        lmax = int(d["lmax"])
        n_lncl = lmax - 2
        L, m, _ = packed_lm(lmax)
        phi = d["phi_samples"]
        alm_s = d["alm_samples"]
        if phi.shape[1] != L.size or alm_s.shape[1] - n_lncl != L.size:
            raise SystemExit(f"{os.path.basename(f)}: field width does not match packed_lm")
        out["z_phi"].append(mode_z(phi, d["phi_true_packed"]))
        out["z_alm"].append(mode_z(alm_s[:, n_lncl:], d["alm_true_packed"]))
        out["cltt"].append(spectrum_bins(alm_s[:, :n_lncl], lmax))
        out["clpp"].append(spectrum_bins(d["cl_phiphi_samples"], lmax))
        out["sphi"].append(field_power_bins(phi, L, m, lmax))
        print(f"  read {os.path.basename(f)}", flush=True)
    return lmax, out


def z_table(z, L, m, lmax, label):
    """Print and return sd(z), mean(z) per bin, all modes and split by m = 0 / m != 0."""
    rows = {}
    print(f"\n  {label}: per-mode z over {z.shape[0]} skies (calibrated: sd 1, mean 0)")
    print("  bin        sd(z) all        sd(z) m=0        sd(z) m!=0       mean(z) all")
    for lo, hi in BINS:
        sel = (L >= lo) & (L < min(hi, lmax))
        cells = []
        for mask in (sel, sel & (m == 0), sel & (m != 0)):
            v = z[:, mask].ravel()
            sd = v.std(ddof=1)
            cells.append((sd, sd / np.sqrt(2.0 * (v.size - 1))))
        v = z[:, sel].ravel()
        mean, se = v.mean(), v.std(ddof=1) / np.sqrt(v.size)
        rows[(lo, hi)] = (cells, (mean, se))
        print(f"  [{lo:2d},{min(hi, lmax):2d})   "
              + "".join(f"{s:6.3f} ± {e:5.3f}    " for s, e in cells)
              + f"{mean:+.3f} ± {se:.3f}")
    return rows


def stacked_m0(z, L, m, is_real, Lmax_show=6):
    """Mean z over skies per mode; chi^2 against N(0, 1/n_sky) for m = 0 and m != 0."""
    n = z.shape[0]
    zbar = z.mean(axis=0) * np.sqrt(n)        # ~ N(0, 1) per mode if no coherent residual
    res = {}
    print(f"\n  W9: stacked phi residual over {n} skies, sqrt(n) * mean z per mode")
    for name, sel in (("m=0", m == 0), ("m!=0", m != 0)):
        chi2 = float(np.sum(zbar[sel] ** 2))
        k = int(sel.sum())
        p = float(stats.chi2.sf(chi2, k))
        res[name] = (chi2, k, p)
        print(f"    {name:5s}: chi2 {chi2:8.1f} / {k} modes, p = {p:.3f}")
    low = (m == 0) & (L < Lmax_show) & is_real
    print("    m=0 modes at L < %d: " % Lmax_show
          + ", ".join(f"L={L_:d} {v:+.2f}" for L_, v in zip(L[low], zbar[low])))
    return res, zbar


def corr_report(xs, ys, label, n_rep, rng, thin_iid):
    r_all = pooled_corr(xs, ys)
    r_thin = pooled_corr([a[::thin_iid] for a in xs], [b[::thin_iid] for b in ys])
    n_iid = null_abs95(xs, ys, n_rep, rng, "iid", thin=thin_iid)
    n_shift = null_abs95(xs, ys, n_rep, rng, "shift")
    print(f"\n  S2: C_l^TT x {label} (rows C_l bins, columns {label} bins)")
    print(f"    r (all draws) / 95% circular-shift null;  r (thin {thin_iid}) / 95% iid null")
    for i, (lo, hi) in enumerate(BINS):
        print(f"    C_l[{lo:2d},{hi:2d})  "
              + "  ".join(f"{r_all[i, j]:+.3f}/{n_shift[i, j]:.3f}"
                          + ("*" if abs(r_all[i, j]) > n_shift[i, j] else " ")
                          for j in range(len(BINS)))
              + "   |  "
              + "  ".join(f"{r_thin[i, j]:+.3f}/{n_iid[i, j]:.3f}"
                          + ("*" if abs(r_thin[i, j]) > n_iid[i, j] else " ")
                          for j in range(len(BINS))))
    print(f"    cells outside the shift null: {int(np.sum(np.abs(r_all) > n_shift))}/16; "
          f"outside the iid null at thin {thin_iid}: {int(np.sum(np.abs(r_thin) > n_iid))}/16 "
          f"(0.8 expected by chance)")
    return r_all, n_shift, r_thin, n_iid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_rep", type=int, default=1000)
    ap.add_argument("--thin_iid", type=int, default=45, help="figure 6's thinning")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    files = chain_files(a.indir)
    print(f"=== review chain checks: {len(files)} chains from {a.indir} ===")
    lmax, c = collect(files)
    L, m, is_real = packed_lm(lmax)
    z_phi, z_alm = np.array(c["z_phi"]), np.array(c["z_alm"])
    z_table(z_phi, L, m, lmax, "F2 phi_LM")
    z_table(z_alm, L, m, lmax, "F2 a_lm")
    w9, zbar = stacked_m0(z_phi, L, m, is_real)
    rng = np.random.default_rng(a.seed)
    r_pp = corr_report(c["cltt"], c["clpp"], "C_L^phiphi", a.n_rep, rng, a.thin_iid)
    r_sp = corr_report(c["cltt"], c["sphi"], "S^phi_L/(2L+1)", a.n_rep, rng, a.thin_iid)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, z_phi=z_phi, z_alm=z_alm, L=L, m=m, zbar_phi=zbar,
             w9_chi2=np.array([w9["m=0"][0], w9["m!=0"][0]]),
             r_clpp=r_pp[0], null_shift_clpp=r_pp[1], r_clpp_thin=r_pp[2], null_iid_clpp=r_pp[3],
             r_sphi=r_sp[0], null_shift_sphi=r_sp[1], r_sphi_thin=r_sp[2], null_iid_sphi=r_sp[3],
             files=np.array([os.path.basename(f) for f in files]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
