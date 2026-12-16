"""Cold review 2026-12-09, ROADMAP A2: figure 6 rebuilt as a contrast, from saved products only.

The C_l^TT x C_L^phiphi posterior correlation per (C_l bin, C_L bin) cell, on the 48 strict skies,
for the reference sampler and the learned (spectra-level NPE) posterior: the per-sky posterior
correlation of the bin-averaged ln C, averaged over skies, with its standard error over skies
(npe_vs_exact.py's corr_exact / corr_learned, the statistic of figure A2(c)). A cell is marked
when |mean| > K_SE standard errors (K_SE = 3: 16 cells, so about 0.04 false marks per panel).

Panels (one PDF each, single column):
  joint_coupling_reference  the reference posterior;
  joint_coupling_learned    the learned posterior, same colour scale.
Caption facts printed (not drawn), including the all-draw pooled correlations against the
circular-shift null from review_chain_checks.py for both ensembles.

Usage:
  PYTHONPATH=diffcmb:scripts:scripts/paper .venv/bin/python scripts/paper/fig_joint_coupling.py \
      --vs results/analysis/npe_sims_l64_A3000_n30_nu30/flow_maf5x256/vs_exact_strict.npz \
      --checks results/analysis/review_20261209 --outdir results/analysis/review_20261209/fig_joint_coupling
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402

K_SE = 3.0
LIM = 0.15
N_TT = 4  # the first four of the eight bins are C_l^TT, the last four C_L^phiphi


def cross_block(corr):
    """(n_sky, 8, 8) per-sky correlation matrices -> (mean, SE) of the C_l^TT x C_L^phiphi block."""
    block = np.asarray(corr)[:, :N_TT, N_TT:]
    return block.mean(axis=0), block.std(axis=0, ddof=1) / np.sqrt(block.shape[0])


def significant(mean, se, k=K_SE):
    return np.abs(mean) > k * se


def _label(lo, hi):
    return f"[{lo},{hi})"


def plot_panel(mean, se, bins, title, outpath):
    fig, ax = plt.subplots(figsize=(ps.FIG_1COL[0], 2.75))
    im = ax.imshow(mean, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    sig = significant(mean, se)
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            txt = f"${mean[i, j]:+.3f}$" + ("*" if sig[i, j] else "")
            col = "white" if abs(mean[i, j]) > 0.65 * LIM else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.3, color=col)
    ax.set_xticks(range(N_TT), [_label(*b) for b in bins[N_TT:]], fontsize=6.3)
    ax.set_yticks(range(N_TT), [_label(*b) for b in bins[:N_TT]], fontsize=6.3)
    ax.set_xlabel(r"$C_L^{\phi\phi}$ bin")
    ax.set_ylabel(r"$C_\ell^{TT}$ bin", labelpad=1)
    ax.tick_params(top=False, right=False)
    ax.set_title(title, fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.025)
    cb.set_label(r"posterior correlation $r$", fontsize=7)
    cb.ax.tick_params(labelsize=6.3)
    ps.save(fig, outpath)


def print_pooled(checks_dir):
    for ens in ("strict", "long"):
        path = os.path.join(checks_dir, f"chain_checks_{ens}.npz")
        if not os.path.exists(path):
            print(f"  no {path}")
            continue
        d = np.load(path)
        for key, name in (("clpp", "C_L^phiphi"), ("sphi", "S^phi_L")):
            r, null = d[f"r_{key}"], d[f"null_shift_{key}"]
            out = np.argwhere(np.abs(r) > null)
            cells = ", ".join(f"C_l bin {i} x {name} bin {j}: {r[i, j]:+.3f} (null {null[i, j]:.3f})"
                              for i, j in out)
            print(f"  {ens}, all draws vs circular-shift null, x {name}: {len(out)}/16 outside; {cells}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vs", required=True)
    p.add_argument("--checks", required=True, help="dir with chain_checks_{strict,long}.npz")
    p.add_argument("--outdir", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    vs = np.load(a.vs, allow_pickle=True)
    bins = [tuple(int(x) for x in b) for b in vs["bins"]]
    blocks = [str(b) for b in vs["bin_blocks"]]
    if blocks[:N_TT] != ["C_l^TT"] * N_TT or blocks[N_TT:] != ["C_L^phiphi"] * N_TT:
        raise SystemExit(f"{a.vs}: unexpected bin blocks {blocks}")
    ref = cross_block(vs["corr_exact"])
    lrn = cross_block(vs["corr_learned"])
    plot_panel(*ref, bins, "reference sampler", os.path.join(a.outdir, "joint_coupling_reference.pdf"))
    plot_panel(*lrn, bins, "learned (spectra-level)", os.path.join(a.outdir, "joint_coupling_learned.pdf"))
    n = np.asarray(vs["corr_exact"]).shape[0]
    print(f"\nCAPTION FACTS ({n} strict skies; mean per-sky posterior r +- SE; * = |r| > {K_SE:g} SE):")
    for name, (m, s) in (("reference", ref), ("learned", lrn)):
        sig = np.argwhere(significant(m, s))
        print(f"  {name}: " + "; ".join(f"T{_label(*bins[i])} x phi{_label(*bins[N_TT + j])} "
                                        f"{m[i, j]:+.3f} +- {s[i, j]:.3f}" for i, j in sig))
    i30 = bins.index((30, 60))
    j30 = bins[N_TT:].index((30, 60))
    print(f"  T[30,60) x phi[30,60): reference {ref[0][i30, j30]:+.3f} +- {ref[1][i30, j30]:.3f}, "
          f"learned {lrn[0][i30, j30]:+.3f} +- {lrn[1][i30, j30]:.3f}")
    print_pooled(a.checks)


if __name__ == "__main__":
    main()
