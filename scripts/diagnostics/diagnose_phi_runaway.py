"""Per sky of an ensemble: ln(C_L^phiphi / truth), bin-averaged, by sixths of the chain, and the
last third's mean over its sd (ROADMAP T1.2a, the A_phi = 1 trap; a runaway climbs by >~ +0.5 in
[30,60) from the first sixth and plateaus, at +0.9 to +3.2 so far; a frozen offset sits flat
at |z| >~ 3).

Each sky gets a label from those rules, in [30,60): `runaway` if the last sixth sits
>= RUNAWAY_CLIMB above the first, or if it sits at a high plateau (>= RUNAWAY_LEVEL with
|z_last| >= FROZEN_Z; this catches a chain that jumped within the first sixth, e.g. no-mask r031
of the scale-0.03 rescale run at +0.93); else `frozen` if |z_last| >= FROZEN_Z; else `clean`.
RUNAWAY_LEVEL sits between the largest frozen offset seen (+0.41) and the smallest runaway
plateau (+0.86). The rules are heuristics, not a calibrated test. `--baseline DIR` (one per ENSEMBLE_DIR, same
order) pairs each sky with the same realization in another run, e.g. the rescale-move run against
the no-move run; the pair must share `cl_phiphi_true` or it is refused. Chains made with the
phi rescale move before its 2026-11-28 prior fix are refused (scripts/calibration/rescale_guard.py).

Usage: PYTHONPATH=diffcmb .venv/bin/python scripts/diagnostics/diagnose_phi_runaway.py ENSEMBLE_DIR [ENSEMBLE_DIR ...]
           [--baseline BASE_DIR [BASE_DIR ...]]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/
import _paths  # noqa: E402,F401  (puts every script folder on sys.path)
from rescale_guard import require_valid_phi_rescale  # noqa: E402

BINS = {"[10,30)": (10, 30), "[30,60)": (30, 60), "[60,64)": (60, 64)}
RUNAWAY_CLIMB = 0.5
RUNAWAY_LEVEL = 0.6
FROZEN_Z = 3.0


def sky_profile(f):
    """(sixths, z_last, end of [10,30), end of [60,64), cl_phiphi_true) of one chain, [30,60) first."""
    d = np.load(f)
    require_valid_phi_rescale(d, f)
    lmax = int(d["lmax"])
    s = d["cl_phiphi_samples"]
    truth = np.asarray(d["cl_phiphi_true"], dtype=np.float64)
    t = np.log(truth[2:lmax])
    out = {}
    for name, (lo, hi) in BINS.items():
        x = s[:, lo - 2:hi - 2].mean(1) - t[lo - 2:hi - 2].mean()
        six = [c.mean() for c in np.array_split(x, 6)]
        last = x[len(x) * 2 // 3:]
        out[name] = (six, last.mean() / last.std())
    return out["[30,60)"][0], out["[30,60)"][1], out["[10,30)"][0][-1], out["[60,64)"][0][-1], truth


def label(six, z_last):
    if six[-1] - six[0] >= RUNAWAY_CLIMB:
        return "runaway"
    if six[-1] >= RUNAWAY_LEVEL and abs(z_last) >= FROZEN_Z:
        return "runaway"
    if abs(z_last) >= FROZEN_Z:
        return "frozen"
    return "clean"


def chains(indir):
    return {f[-7:-4]: f for f in sorted(glob.glob(f"{indir}/chain_r[0-9][0-9][0-9].npz"))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("indirs", nargs="+")
    p.add_argument("--baseline", nargs="+", default=None,
                   help="one directory per ENSEMBLE_DIR to pair each sky with")
    args = p.parse_args(argv)
    if args.baseline is not None and len(args.baseline) != len(args.indirs):
        raise SystemExit("--baseline needs exactly one directory per ENSEMBLE_DIR")

    for k, indir in enumerate(args.indirs):
        print("==", indir)
        base = chains(args.baseline[k]) if args.baseline else {}
        counts = {"runaway": 0, "frozen": 0, "clean": 0}
        base_counts = {"runaway": 0, "frozen": 0, "clean": 0}
        for r, f in chains(indir).items():
            six, z, end_lo, end_hi, truth = sky_profile(f)
            lab = label(six, z)
            counts[lab] += 1
            line = (f"r{r} [30,60) sixths " + " ".join(f"{v:+.2f}" for v in six) +
                    f" | z_last {z:+.1f} | [10,30) end {end_lo:+.2f}  [60,64) end {end_hi:+.2f}"
                    f" | {lab}")
            if r in base:
                bsix, bz, _, _, btruth = sky_profile(base[r])
                if not np.array_equal(btruth, truth):
                    raise SystemExit(f"r{r}: cl_phiphi_true differs from {base[r]}; not the same sky")
                blab = label(bsix, bz)
                base_counts[blab] += 1
                line += f" | baseline end {bsix[-1]:+.2f} z {bz:+.1f} {blab}"
            print(line)
        n = sum(counts.values())
        print(f"   {n} skies: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
        if base:
            nb = sum(base_counts.values())
            print(f"   baseline, same {nb} skies: " + ", ".join(f"{v} {k}" for k, v in base_counts.items()))


if __name__ == "__main__":
    main()
