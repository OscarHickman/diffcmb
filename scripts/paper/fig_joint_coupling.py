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


def plot_panel(mean, se, bins, title, tag, show_ylabel, outpath):
    size = 2.02
    left = 0.66 if show_ylabel else 0.04
    right = 0.03
    bottom, top = 0.24, 0.23
    w = left + size + right
    h = bottom + size + top
    fig = plt.figure(figsize=(w, h), layout="none")
    ax = fig.add_axes([left / w, bottom / h, size / w, size / h])
    im = ax.imshow(mean, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    sig = significant(mean, se)
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            txt = f"${mean[i, j]:+.3f}$" + ("*" if sig[i, j] else "")
            col = "white" if abs(mean[i, j]) > 0.65 * LIM else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.0, color=col)
    ax.set_xticks(range(N_TT), [_label(*b) for b in bins[N_TT:]], fontsize=8.2)
    if show_ylabel:
        ax.set_yticks(range(N_TT), [_label(*b) for b in bins[:N_TT]], fontsize=8.2)
        ax.set_ylabel(r"$C_\ell^{TT}$ bin", fontsize=9.5, labelpad=3)
    else:
        ax.set_yticks(range(N_TT), [""] * N_TT)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(which="major", direction="out", top=False, right=False,
                   left=show_ylabel, length=2.8, width=0.8)
    ax.set_title(title, fontsize=9.2, pad=4)
    ps.panel_label(ax, f"({tag})", xy=(-0.31 if show_ylabel else -0.01, 1.095), fontsize=9.5)
    ps.save(fig, outpath)
    return im


def plot_colorbar(outpath):
    size = 2.02
    bottom, top = 0.24, 0.23
    w, h = 0.72, bottom + size + top
    fig = plt.figure(figsize=(w, h), layout="none")
    cax = fig.add_axes([0.05 / w, bottom / h, 0.13 / w, size / h])
    norm = plt.Normalize(vmin=-LIM, vmax=LIM)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([-0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15])
    cb.ax.yaxis.set_minor_locator(plt.NullLocator())
    cb.set_label(r"Posterior correlation $r$", fontsize=9.2, labelpad=3)
    cb.ax.tick_params(labelsize=8.2, length=2.8, width=0.75, direction="out")
    cb.outline.set_linewidth(0.8)
    ps.save(fig, outpath)


def plot_xlabel(outpath):
    size = 2.02
    w_ref = 0.66 + size + 0.03
    w_lrn = 0.04 + size + 0.03
    w_cb = 0.72
    total_w = w_ref + w_lrn + w_cb
    x0 = 0.66
    x1 = w_ref + 0.04 + size
    fig = plt.figure(figsize=(total_w, 0.21), layout="none")
    fig.text(0.5 * (x0 + x1) / total_w, 0.45, r"$C_L^{\phi\phi}$ bin",
             ha="center", va="center", fontsize=9.5)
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
    plot_panel(*ref, bins, "Reference sampler", "a", True,
               os.path.join(a.outdir, "joint_coupling_reference.pdf"))
    plot_panel(*lrn, bins, "Spectra-only NPE", "b", False,
               os.path.join(a.outdir, "joint_coupling_learned.pdf"))
    plot_colorbar(os.path.join(a.outdir, "joint_coupling_colorbar.pdf"))
    plot_xlabel(os.path.join(a.outdir, "joint_coupling_xlabel.pdf"))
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
