"""Learned vs exact posterior (ROADMAP T1.1): the benchmark's figure.

Reads the saved products of one flow directory, never the flow itself:
  vs_exact_strict.npz  npe_vs_exact.py, 48 strict skies (shift, width ratio, correlations)
  sbc_heldout.npz      npe_sbc.py, held-out SBC ranks per bin
  c2st_strict.npz      npe_c2st.py, per-sky classifier accuracies (optional)

Panels (one PDF each, single column):
  npe_width_ratio   learned sd / exact sd per bin, mean over skies with per-sky points
                    (the headline: the information the spectra-level summaries lose);
  npe_width_ratio_ell
                    the same per multipole, mean +- SE over skies (only if the product has
                    width_ratio_ell, saved by npe_vs_exact.py since 2026-10-21): does the gap
                    sit at every l or a few? The band edge is shaded;
  npe_shift         (learned mean - exact mean) / exact sd per bin, mean +- SE over skies;
  npe_sbc_cltt, npe_sbc_clpp
                    held-out SBC rank histograms per bin against the simulated
                    discrete-uniform band (fig1_validation.uniform_band);
  npe_corr          mean correlation matrix of the 8 bin-averaged ln C, learned - exact;
  npe_c2st          per-sky C2ST accuracy: raw, shape-only (each class standardised),
                    and the exact-vs-exact nulls.
The [60,64) band edge is drawn hollow and left out of every pooled number
(npe_vs_exact.py's convention). Caption facts are printed, not drawn.

Usage:
  PYTHONPATH=diffcmb:scripts:scripts/paper .venv/bin/python scripts/paper/fig_npe.py \
      --flow results/analysis/npe_sims_l64_A3000_n30_nu30/flow_maf5x256 --outdir <plots>/appendix
      (make figure-npe then moves the three headline panels to <plots>/figure7)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

ps.apply()  # installs Agg + paper rcParams before pyplot is touched
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from fig1_validation import N_HIST_BINS, uniform_band  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BAND_EDGE_LO = 60  # npe_vs_exact.BAND_EDGE_LO: reported, never pooled
HEADLINE_BIN = (30, 60)
# npe_sbc.bin_slices block names -> (label, colour, x offset so the two spectra do not overlap)
TT, PP = "C_l^TT", "C_L^phiphi"
BLOCKS = {TT: (r"$C_\ell^{TT}$", ps.COL_CLTT, -0.8), PP: (r"$C_L^{\phi\phi}$", ps.COL_CLPP, 0.8)}


def load(flow_dir):
    """The three products, checked to come from this flow and to share one bin grid."""
    vs = np.load(os.path.join(flow_dir, "vs_exact_strict.npz"))
    sbc = np.load(os.path.join(flow_dir, "sbc_heldout.npz"))
    c2st_path = os.path.join(flow_dir, "c2st_strict.npz")
    c2st = np.load(c2st_path) if os.path.exists(c2st_path) else None
    flow = os.path.normpath(flow_dir)
    for name, d in (("vs_exact_strict", vs), ("sbc_heldout", sbc), ("c2st_strict", c2st)):
        if d is not None and os.path.normpath(str(d["flow"])) != flow:
            raise SystemExit(f"{name}.npz was made by {d['flow']}, not {flow_dir}")
    if not (np.array_equal(vs["bins"], sbc["bins"])
            and np.array_equal(vs["bin_blocks"], sbc["bin_blocks"])):
        raise SystemExit("vs_exact_strict and sbc_heldout use different bins")
    return vs, sbc, c2st


def _bin_label(lo, hi):
    return f"[{lo},{hi})"


def _centres(bins):
    return 0.5 * (bins[:, 0] + bins[:, 1] - 1)


def _per_block(ax, vs, values, err, ylabel, ref):
    """Mean +- err per bin for both spectra; the band edge hollow."""
    bins, blocks = vs["bins"], vs["bin_blocks"]
    for block, (label, col, off) in BLOCKS.items():
        sel = blocks == block
        x = _centres(bins[sel]) + off
        edge = bins[sel][:, 0] >= BAND_EDGE_LO
        for mask, face in ((~edge, col), (edge, "white")):
            ax.errorbar(x[mask], values[sel][mask], yerr=err[sel][mask], fmt="o", color=col,
                        mfc=face, ms=3.8, capsize=2.0, lw=1.05, elinewidth=0.9,
                        label=label if face == col else None)
    ax.axhline(ref, color="0.45", lw=0.85, ls="--", zorder=0)
    ax.set_xlim(0, 64)
    ax.set_ylabel(ylabel, fontsize=9.2, labelpad=2)


def _headline(vs, block):
    j = np.flatnonzero((vs["bin_blocks"] == block) & (vs["bins"][:, 0] == HEADLINE_BIN[0])
                       & (vs["bins"][:, 1] == HEADLINE_BIN[1]))[0]
    return j


def _panel_3col(w_p, lf, rt=0.04, h_p=1.64, bt=0.21, tp=0.04):
    fig = plt.figure(figsize=(w_p, h_p), layout="none")
    ax = fig.add_axes([lf / w_p, bt / h_p, (w_p - lf - rt) / w_p, (h_p - bt - tp) / h_p])
    return fig, ax


def plot_width_ratio(vs, outpath):
    wr = vs["width_ratio"]
    fig, ax = _panel_3col(w_p=2.32, lf=0.50, rt=0.09)
    rng = np.random.default_rng(3)
    for block, (_, col, off) in BLOCKS.items():
        sel = np.flatnonzero(vs["bin_blocks"] == block)
        for j in sel:
            x = _centres(vs["bins"][j:j + 1])[0] + off + rng.uniform(-0.35, 0.35, wr.shape[0])
            ax.scatter(x, wr[:, j], s=2.6, color=col, alpha=0.25, lw=0, zorder=1)
    se = wr.std(0, ddof=1) / np.sqrt(wr.shape[0])
    _per_block(ax, vs, wr.mean(0), se, r"Width ratio $\sigma_{\rm lrn}/\sigma_{\rm ref}$", 1.0)
    ymax = max(1.92, float(np.max(wr)) * 1.05)
    ax.set_ylim(0.92, ymax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.14, 0.99), fontsize=7.8, handletextpad=0.25)
    ps.panel_label(ax, "(a)", xy=(0.03, 0.95), fontsize=9.5)
    ps.save(fig, outpath)


def per_ell_mean(vs, lo, hi):
    """Mean over skies and over l in [lo, hi) of the per-multipole width ratio, per block."""
    w = vs["width_ratio_ell"].mean(0)
    n = w.size // 2
    sel = slice(lo - 2, hi - 2)
    return {TT: w[:n][sel].mean(), PP: w[n:][sel].mean()}


def plot_width_ratio_ell(vs, outpath):
    w = vs["width_ratio_ell"]
    n = w.shape[1] // 2
    ell = np.arange(2, 2 + n)
    fig, ax = _panel_3col(w_p=2.31, lf=0.49, rt=0.09)
    ax.axvline(BAND_EDGE_LO - 0.5, color="0.45", lw=0.9, ls=":", zorder=0)
    for k, (label, col, _) in enumerate(BLOCKS.values()):  # TT columns first, then PP
        x = w[:, k * n:(k + 1) * n]
        m, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(x.shape[0])
        ax.fill_between(ell, m - se, m + se, color=col, alpha=0.22, lw=0)
        ax.plot(ell, m, color=col, lw=1.15, label=label)
    ax.axhline(1.0, color="0.45", lw=0.85, ls="--", zorder=0)
    ax.set_xlim(1.5, ell[-1] + 0.5)
    ymax = max(1.75, float(w.mean(0).max()) * 1.06)
    ax.set_ylim(min(0.90, float(w.mean(0).min()) - 0.05), ymax)
    ax.set_ylabel(r"Per-mode $\sigma_{\rm lrn}/\sigma_{\rm ref}$", fontsize=9.2, labelpad=2)
    ps.panel_label(ax, "(b)", xy=(0.03, 0.95), fontsize=9.5)
    ps.save(fig, outpath)


def plot_shift(vs, outpath):
    sh = vs["shift"]
    n = sh.shape[0]
    mean, se = sh.mean(0), sh.std(0, ddof=1) / np.sqrt(n)
    fig, ax = _panel_3col(w_p=2.37, lf=0.57, rt=0.07)
    _per_block(ax, vs, mean, se, r"Mean shift $[\sigma_{\rm ref}]$", 0.0)
    lo = min(-0.26, float((mean - se).min()) - 0.06)
    hi = max(0.36, float((mean + se).max()) + 0.08)
    ax.set_ylim(lo, hi)
    ps.panel_label(ax, "(c)", xy=(0.03, 0.95), fontsize=9.5)
    ps.save(fig, outpath)
    return mean / se


def plot_npe_xlabel(outpath):
    total_w = 2.32 + 2.31 + 2.37
    x_mid = 0.5 * (0.50 + (total_w - 0.07))
    fig = plt.figure(figsize=(total_w, 0.16), layout="none")
    fig.text(x_mid / total_w, 0.52, r"Multipole $\ell$ or $L$", ha="center", va="center", fontsize=9.5)
    ps.save(fig, outpath)


def plot_sbc(sbc, block, outpath, tag="a", show_y=True):
    n_draws = int(sbc["n_draws"])
    sel = np.flatnonzero(sbc["bin_blocks"] == block)
    ranks = sbc["bin_ranks"]
    label = BLOCKS[block][0]
    axes_w, h_p, bt, tp = 3.00, 1.84, 0.21, 0.05
    lf = 0.45 if show_y else 0.09
    rt = 0.08 if show_y else 0.09
    w_p = lf + axes_w + rt
    fig = plt.figure(figsize=(w_p, h_p), layout="none")
    ax = fig.add_axes([lf / w_p, bt / h_p, axes_w / w_p, (h_p - bt - tp) / h_p])
    b68, b95 = uniform_band(ranks.shape[0], n_draws)
    edges = np.linspace(0, 1, N_HIST_BINS + 1)
    ax.stairs(b95[1], edges, baseline=b95[0], fill=True, color=ps.COL_NULL, alpha=0.24, lw=0,
              label="Uniform 95%")
    ax.stairs(b68[1], edges, baseline=b68[0], fill=True, color=ps.COL_NULL, alpha=0.42, lw=0,
              label="Uniform 68%")
    # One shade of the block's own colour per band, darkest first (house palette,
    # no colour map): the block colour already means C_l^TT or C_L^phiphi elsewhere.
    base = np.asarray(mcolors.to_rgb(BLOCKS[block][1]))
    shades = [tuple((1 - f) * base + f) for f in np.linspace(0.0, 0.6, sel.size)]
    for c, j in zip(shades, sel):
        u = (ranks[:, j] + 0.5) / (n_draws + 1.0)
        lo, hi = sbc["bins"][j]
        ax.hist(u, bins=N_HIST_BINS, range=(0, 1), histtype="step", density=True, color=c,
                lw=1.15, ls=":" if lo >= BAND_EDGE_LO else "-", label=_bin_label(lo, hi))
    ax.axhline(1.0, color="0.6", lw=0.6, ls="-", zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.68, 1.52)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_yticks([0.8, 1.0, 1.2, 1.4])
    if show_y:
        ax.set_ylabel("Density", fontsize=9.5, labelpad=2)
    else:
        ax.set_yticklabels([])
    h, lab = ax.get_legend_handles_labels()
    keep = [k for k, t in enumerate(lab) if not t.startswith("Uniform")]
    ax.legend([h[k] for k in keep], [lab[k] for k in keep], title=label, loc="upper right",
              ncol=2, fontsize=7.0, title_fontsize=8.0, columnspacing=0.65, handlelength=1.25)
    ps.panel_label(ax, f"({tag})", xy=(0.03, 0.95), fontsize=9.5)
    ps.save(fig, outpath)


def plot_sbc_xlabel(outpath):
    axes_w = 3.00
    w_a = 0.45 + axes_w + 0.08
    w_b = 0.09 + axes_w + 0.09
    total_w = w_a + w_b
    x_mid = 0.5 * (0.45 + (total_w - 0.09))
    fig = plt.figure(figsize=(total_w, 0.16), layout="none")
    fig.text(x_mid / total_w, 0.52, r"Normalised rank $u$", ha="center", va="center", fontsize=9.5)
    ps.save(fig, outpath)


def plot_corr(vs, outpath):
    diff = vs["corr_learned"].mean(0) - vs["corr_exact"].mean(0)
    short = {TT: "T", PP: r"\phi"}
    names = [short[b] + _bin_label(lo, hi) for b, (lo, hi) in zip(vs["bin_blocks"], vs["bins"])]
    lim = 0.2
    size = 1.68
    left, bottom = 0.65, 0.52
    w = left + size + 0.86
    h = bottom + size + 0.12
    fig = plt.figure(figsize=(w, h), layout="none")
    ax = fig.add_axes([left / w, bottom / h, size / w, size / h])
    cax = fig.add_axes([(left + size + 0.07) / w, bottom / h, 0.10 / w, size / h])
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            if i != j:
                col = "white" if abs(diff[i, j]) > 0.65 * lim else "black"
                ax.text(j, i, f"{diff[i, j]:+.2f}".replace("+0.", "+.").replace("-0.", "-."),
                        ha="center", va="center", fontsize=6.2, color=col)
    ticks = [f"${n}$" for n in names]
    ax.set_xticks(range(len(names)), ticks, rotation=90, fontsize=7.2)
    ax.set_yticks(range(len(names)), ticks, fontsize=7.2)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(which="major", direction="out", top=False, right=False, length=2.5, width=0.75)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_minor_locator(plt.NullLocator())
    cb.set_label(r"$r_{\rm learned}-r_{\rm ref}$", fontsize=8.5, labelpad=2)
    cb.ax.tick_params(labelsize=7.5, length=2.5, width=0.7, direction="out")
    ps.panel_label(ax, "(c)", xy=(-0.35, 1.03), fontsize=9.5)
    off = ~np.eye(diff.shape[0], dtype=bool)
    ps.save(fig, outpath)
    return np.max(np.abs(diff[off]))


def plot_c2st(c2st, outpath):
    """Per-sky C2ST accuracies. The standardised comparison uses shape_matched
    when the product has it (npe_c2st.py, 2026-11-04)."""
    shape_key = "shape_matched" if "shape_matched" in c2st.files else "shape"
    w, h = 3.55, 2.22
    lf, bt, rt, tp = 0.42, 0.38, 0.08, 0.06
    fig = plt.figure(figsize=(w, h), layout="none")
    ax = fig.add_axes([lf / w, bt / h, (w - lf - rt) / w, (h - bt - tp) / h])
    edges = np.linspace(0.3, 1.0, 29)
    series = (("raw", "Learned vs ref. (raw)", ps.COL_AWARE, "-"),
              ("null", "Ref. vs ref. (raw)", ps.COL_AWARE, ":"),
              (shape_key, "Learned vs ref. (std.)", ps.COL_ALTMAP, "-"),
              ("null_shape", "Ref. vs ref. (std.)", ps.COL_ALTMAP, ":"))
    ymax = 0
    for key, label, col, ls in series:
        vals, _, _ = ax.hist(c2st[key], bins=edges, histtype="step", color=col, ls=ls, lw=1.25, label=label)
        ymax = max(ymax, float(np.max(vals)))
    ax.axvline(0.5, color="0.45", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("Classifier accuracy per sky", fontsize=9.5, labelpad=2)
    ax.set_ylabel("Number of skies", fontsize=9.5, labelpad=2)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, max(24, np.ceil(ymax * 1.42)))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper right", fontsize=7.0, handlelength=1.5)
    d = c2st[shape_key] - c2st["null_shape"]
    ps.panel_label(ax, "(d)", xy=(0.03, 0.95), fontsize=9.5)
    ps.save(fig, outpath)
    return shape_key, d


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--flow", required=True, help="flow directory holding the saved products")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    vs, sbc, c2st = load(a.flow)
    out = lambda name: os.path.join(a.outdir, f"{name}.pdf")  # noqa: E731

    plot_width_ratio(vs, out("npe_width_ratio"))
    has_ell = "width_ratio_ell" in vs.files
    if has_ell:
        plot_width_ratio_ell(vs, out("npe_width_ratio_ell"))
    z = plot_shift(vs, out("npe_shift"))
    plot_npe_xlabel(out("npe_xlabel"))
    for block, name, tag, sy in ((TT, "npe_sbc_cltt", "a", True), (PP, "npe_sbc_clpp", "b", False)):
        plot_sbc(sbc, block, out(name), tag=tag, show_y=sy)
    plot_sbc_xlabel(out("npe_sbc_xlabel"))
    dmax = plot_corr(vs, out("npe_corr"))
    c2st_diff = None
    if c2st is not None:
        c2st_diff = plot_c2st(c2st, out("npe_c2st"))

    wr = vs["width_ratio"]
    print("\nCAPTION FACTS (do not draw these into the panels):")
    print(f"  flow {a.flow}; exact reference {vs['chains_dir']} ({wr.shape[0]} strict skies, "
          f"{int(vs['n_learned'])} learned draws each)")
    print(f"  held-out SBC: {sbc['bin_ranks'].shape[0]} sims x {int(sbc['n_draws'])} draws; "
          f"per-bin p {np.array2string(sbc['bin_p'], precision=2)}")
    print(f"  {'block':>10} {'bin':>8} {'width':>6} {'shift':>7} {'z':>6}")
    for j, (b, (lo, hi)) in enumerate(zip(vs["bin_blocks"], vs["bins"])):
        flag = "  band edge, not pooled" if lo >= BAND_EDGE_LO else ""
        print(f"  {b:>10} {_bin_label(lo, hi):>8} {wr[:, j].mean():6.2f} "
              f"{vs['shift'][:, j].mean():+7.2f} {z[j]:+6.2f}{flag}")
    print(f"  correlation structure: max |r_learned - r_exact| = {dmax:.3f}")
    if has_ell:
        for lo, hi in ((2, 10), (10, 30), (30, 60), (60, 64)):
            h = per_ell_mean(vs, lo, hi)
            print(f"  width per multipole, {_bin_label(lo, hi)} mean: C_l^TT {h[TT]:.2f}, "
                  f"C_L^phiphi {h[PP]:.2f}")
    if c2st is not None:
        key, d = c2st_diff
        print(f"  C2ST mean accuracy: raw {c2st['raw'].mean():.3f}, shape {c2st['shape'].mean():.3f};"
              f" exact-vs-exact null raw {c2st['null'].mean():.3f}, "
              f"shape {c2st['null_shape'].mean():.3f}")
        print(f"  standardised learned-vs-exact minus its null ({key}"
              + ("" if key == "shape_matched" else ", NOT matched in sample size")
              + f"): {d.mean():+.3f} +/- {d.std(ddof=1) / np.sqrt(d.size):.3f} (paired s.e.)")


if __name__ == "__main__":
    main()
