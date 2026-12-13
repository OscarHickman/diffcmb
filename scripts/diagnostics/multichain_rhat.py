#!/usr/bin/env python
"""Between-chain R-hat for several chains on one sky (cold review 2026-12-09, A3 / job 3).

Each ensemble chain is a different sky, so figure A1's split-R-hat is within one chain and cannot
see a chain that sits in one mode for the whole run. Job 3 adds chains c1-c3 from dispersed starts
on 8 skies per ensemble. This script puts chain 0 (the ensemble's own chain) beside them and
computes the rank-normalised split-R-hat of Vehtari et al. (2021) over all of a sky's chains,
for every block:

- Block 1: ln C_l^TT, l = 2..lmax-1 (one coordinate per multipole);
- Block 2: the a_lm field power per bin of ``review_chain_checks.BINS`` (as figure 3's ranks),
  and every a_lm coordinate (summarised by median and max per bin);
- Block 3: the phi field power per bin, and every phi_LM coordinate (median and max per bin);
- Block 4: ln C_L^phiphi, L = 2..lmax-1.

It also reports, for each bin's field power, how far apart the chain means sit in units of the
pooled within-chain sd (max |mean_c - mean| / sd_within): the quantity a trapped chain moves.

Reads chain 0 from --chain0 (``chain_rNNN.npz``) and the extra chains from --multi
(``chain_rNNN_c<k>.npz``). Writes one npz (--out) and prints a table and a VERDICT line.
Analysis only; it needs one chain file at a time per sky in memory (~4 x 190 MB).

Usage:
  python scripts/diagnostics/multichain_rhat.py --chain0 <ensemble dir> --multi <multichain dir> \
      --out <file.npz> [--skies 0 1 ...] [--min_chains 2]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
from scipy import special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review_chain_checks import BINS, packed_lm  # noqa: E402

RHAT_TARGET = 1.01  # Vehtari et al. 2021
BLOCKS = ("cltt", "alm", "phi", "clpp")


def multichain_rank_rhat(x: np.ndarray) -> np.ndarray:
    """Rank-normalised split-R-hat over chains, max of bulk and folded (Vehtari et al. 2021).

    x: (n_chain, n_draw, n_coord). Each chain is split in half, so 2 n_chain sequences.
    """
    n_chain, n_draw, n_coord = x.shape
    n = n_draw // 2
    seqs = np.concatenate([x[:, :n], x[:, n:2 * n]], axis=0)  # (2 n_chain, n, k)

    def plain(z):
        w = z.var(axis=1, ddof=1).mean(axis=0)
        b = n * z.mean(axis=1).var(axis=0, ddof=1)
        var_plus = (n - 1) / n * w + b / n
        return np.sqrt(var_plus / np.where(w > 0, w, np.inf))

    def rank_norm(z):
        flat = z.reshape(-1, n_coord)
        r = stats.rankdata(flat, axis=0)
        return special.ndtri((r - 0.375) / (flat.shape[0] + 0.25)).reshape(z.shape)

    bulk = plain(rank_norm(seqs))
    folded = plain(rank_norm(np.abs(seqs - np.median(seqs.reshape(-1, n_coord), axis=0))))
    return np.maximum(bulk, folded)


def mean_separation(x: np.ndarray) -> np.ndarray:
    """max over chains of |chain mean - mean of chain means| / pooled within-chain sd.

    x: (n_chain, n_draw, n_coord)."""
    means = x.mean(axis=1)
    sd = np.sqrt(x.var(axis=1, ddof=1).mean(axis=0))
    return np.max(np.abs(means - means.mean(axis=0)), axis=0) / np.where(sd > 0, sd, np.inf)


def bin_power(samples: np.ndarray, L: np.ndarray, m: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Per draw, the bin's field power: mean over L of sum_m |x_LM|^2 / (2L + 1)."""
    sel = (L >= lo) & (L < hi)
    w = np.where(m[sel] == 0, 1.0, 2.0) / (2.0 * L[sel] + 1.0) / (hi - lo)
    return (w * samples[:, sel] ** 2).sum(axis=1)


def sky_quantities(d, L: np.ndarray, m: np.ndarray, lmax: int) -> dict:
    """The per-draw coordinates of every block for one chain file."""
    n_lncl = lmax - 2
    alm = d["alm_samples"][:, n_lncl:]
    phi = d["phi_samples"]
    bins = [(lo, min(hi, lmax)) for lo, hi in BINS if lo < min(hi, lmax)]
    return {
        "cltt": d["alm_samples"][:, :n_lncl],
        "clpp": d["cl_phiphi_samples"],  # already ln C_L^phiphi (samplers.py stores the log draw)
        "alm_power": np.stack([bin_power(alm, L, m, lo, hi) for lo, hi in bins], axis=1),
        "phi_power": np.stack([bin_power(phi, L, m, lo, hi) for lo, hi in bins], axis=1),
        "alm": alm,
        "phi": phi,
    }


def sky_files(chain0: str, multi: str, r: int) -> list[str]:
    files = [os.path.join(chain0, f"chain_r{r:03d}.npz")]
    files = [f for f in files if os.path.exists(f)]
    files += sorted(f for f in glob.glob(os.path.join(multi, f"chain_r{r:03d}_c[0-9]*.npz"))
                    if not f.endswith("_ckpt.npz"))
    return files


def skies_in(multi: str) -> list[int]:
    pat = re.compile(r"chain_r(\d{3})_c\d+\.npz$")
    return sorted({int(pat.search(f).group(1)) for f in glob.glob(os.path.join(multi, "*.npz"))
                   if pat.search(f)})


def analyse_sky(files: list[str]) -> dict:
    """R-hat and chain-mean separation per block for one sky's chains."""
    per_chain = []
    lmax = None
    truths = None
    for f in files:
        d = np.load(f)
        if lmax is None:
            lmax = int(d["lmax"])
            L, m, _ = packed_lm(lmax)
            truths = (d["alm_true_packed"], d["phi_true_packed"])
        elif int(d["lmax"]) != lmax:
            raise SystemExit(f"{f}: lmax {int(d['lmax'])} differs from {lmax}")
        elif not (np.array_equal(d["alm_true_packed"], truths[0])
                  and np.array_equal(d["phi_true_packed"], truths[1])):
            raise SystemExit(f"{f}: a different sky (truth differs from {files[0]}); refusing")
        per_chain.append(sky_quantities(d, L, m, lmax))
    n_draw = min(q["cltt"].shape[0] for q in per_chain)
    stack = {k: np.stack([q[k][:n_draw] for q in per_chain]) for k in per_chain[0]}
    bins = [(lo, min(hi, lmax)) for lo, hi in BINS if lo < min(hi, lmax)]
    out = {"n_chains": len(files), "n_draws": n_draw, "lmax": lmax, "bins": np.array(bins)}
    for k in ("cltt", "clpp", "alm_power", "phi_power"):
        out[f"rhat_{k}"] = multichain_rank_rhat(stack[k])
        out[f"sep_{k}"] = mean_separation(stack[k])
    for k in ("alm", "phi"):
        rh = multichain_rank_rhat(stack[k])
        out[f"rhat_{k}_median_by_bin"] = np.array(
            [np.median(rh[(L >= lo) & (L < hi)]) for lo, hi in bins])
        out[f"rhat_{k}_max_by_bin"] = np.array(
            [np.max(rh[(L >= lo) & (L < hi)]) for lo, hi in bins])
        out[f"frac_{k}_above"] = float(np.mean(rh > RHAT_TARGET))
    return out


def report(r: int, res: dict) -> bool:
    """Print one sky's line; return True if every block meets the target."""
    worst = {
        "C_l^TT": float(np.max(res["rhat_cltt"])),
        "a_lm power": float(np.max(res["rhat_alm_power"])),
        "phi power": float(np.max(res["rhat_phi_power"])),
        "C_L^pp": float(np.max(res["rhat_clpp"])),
    }
    ok = all(v <= RHAT_TARGET for v in worst.values())
    cells = "  ".join(f"{k} {v:.3f}" for k, v in worst.items())
    sep = float(np.max(res["sep_phi_power"]))
    print(f"r{r:03d} ({res['n_chains']} chains, {res['n_draws']} draws)  max R-hat: {cells};"
          f"  phi-power chain-mean spread {sep:.2f} sd;"
          f"  coords above {RHAT_TARGET}: a_lm {res['frac_alm_above']:.0%},"
          f" phi {res['frac_phi_above']:.0%}  {'ok' if ok else 'ABOVE TARGET'}")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--chain0", required=True, help="ensemble directory with chain_rNNN.npz")
    p.add_argument("--multi", required=True, help="directory with chain_rNNN_c<k>.npz")
    p.add_argument("--out", required=True, help="output .npz")
    p.add_argument("--skies", type=int, nargs="*", default=None,
                   help="default: every sky with at least one extra chain in --multi")
    p.add_argument("--min_chains", type=int, default=2)
    a = p.parse_args(argv)

    skies = a.skies if a.skies else skies_in(a.multi)
    if not skies:
        raise SystemExit(f"no chain_rNNN_c<k>.npz in {a.multi}")
    saved, n_ok, n_done = {}, 0, 0
    print(f"Between-chain rank-normalised split-R-hat (target {RHAT_TARGET}); bins {BINS}")
    for r in skies:
        files = sky_files(a.chain0, a.multi, r)
        if len(files) < a.min_chains:
            print(f"r{r:03d}: {len(files)} chain(s), fewer than {a.min_chains}; skipped")
            continue
        res = analyse_sky(files)
        n_done += 1
        n_ok += report(r, res)
        for k, v in res.items():
            saved[f"r{r:03d}_{k}"] = v
        saved[f"r{r:03d}_files"] = np.array([os.path.basename(f) for f in files])
    np.savez(a.out, skies=np.array(skies), rhat_target=RHAT_TARGET, **saved)
    print(f"\nwrote {a.out}")
    print(f"VERDICT: multichain_rhat ran; {n_ok} of {n_done} skies have every block's "
          f"between-chain R-hat <= {RHAT_TARGET}")
    return 0 if n_done else 1


if __name__ == "__main__":
    sys.exit(main())
