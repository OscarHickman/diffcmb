#!/usr/bin/env python
"""Does today's code rebuild the same sky and start as an existing ensemble chain?

Cold review 2026-12-09, job 3 (several chains per sky): the extra chains c1-c3 are compared
with the ensemble's own chain 0, which for the flat-C_l-prior ensemble was made with the
2026-09 code. This reruns ``coverage_ensemble_chain.py`` for a few sweeps with the settings
of that ensemble and compares everything chain 0 saved that fixes the target and the start:

- the truths: ``cl_true``, ``cl_phiphi_true``, ``cl_phiphi_fid``, ``alm_true_packed``,
  ``phi_true_packed`` (bit-for-bit up to float round-off);
- the start: ``map_steps`` and ``start_cosine_similarity`` (the MAP start is a function of
  the noisy data map, so agreement here also checks the noise draw, which is not saved);
- the run settings saved in the file.

Small: one model build, the 2000-step MAP start and a 2 + 2 sweep chain per sky, on the
login node with the thread count given. Writes only to --workdir.

Usage:
  python scripts/diagnostics/check_chain0_reproduces.py \
      --ens results/analysis/ens_exact_l64_A3000_n30_nu30_long --skies 0 36 \
      --workdir <scratch dir> [--strict]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARRAYS = ("cl_true", "cl_phiphi_true", "cl_phiphi_fid", "alm_true_packed", "phi_true_packed")
SCALARS = ("map_steps", "start_cosine_similarity")
SETTINGS = ("phi_n_lfs", "phi_mass_matrix", "sample_cl_phiphi", "lensing_operator",
            "fiducial", "noisesig", "phi_amplitude", "cl_phiphi_prior_nu", "lmax", "nside",
            "packing_version")
RTOL = 1e-10


def chain_args(r, outdir, strict):
    """The production settings of the A_phi = 3000 ensembles (submit_ensemble_exact_lmax64.slurm,
    MODE=cl4, NU=30, CL_INIT=map; CLNU=30 for strict), with 2 + 2 sweeps."""
    args = ["--realization", str(r), "--lmax", "64", "--nside", "64",
            "--n_burnin", "2", "--n_samples", "2", "--n_lfs", "10", "--phi_n_lfs", "240",
            "--phi_mass_matrix", "prior", "--noisesig", "30", "--phi_amplitude", "3000",
            "--lensing_operator", "exact", "--fiducial", "corrected",
            "--outdir", outdir, "--checkpoint_every", "50",
            "--cl_phiphi_prior_nu", "30", "--cl_init", "map"]
    if strict:
        args += ["--cl_prior_nu", "30"]
    return args


def compare(old, new):
    """Return a list of (key, verdict, detail) rows."""
    rows = []
    for k in ARRAYS:
        a, b = np.asarray(old[k]), np.asarray(new[k])
        if a.shape != b.shape:
            rows.append((k, "DIFFERS", f"shape {a.shape} vs {b.shape}"))
            continue
        scale = max(np.max(np.abs(a)), 1e-300)
        dev = float(np.max(np.abs(a - b)) / scale)
        rows.append((k, "same" if dev <= RTOL else "DIFFERS", f"max rel dev {dev:.2e}"))
    for k in SCALARS:
        a, b = float(old[k]), float(new[k])
        ok = np.isclose(a, b, rtol=1e-8, atol=1e-12)
        rows.append((k, "same" if ok else "DIFFERS", f"{a!r} vs {b!r}"))
    for k in SETTINGS:
        if k not in old.files:
            rows.append((k, "not saved in chain 0", ""))
            continue
        a, b = old[k], new[k]
        ok = np.array_equal(np.asarray(a), np.asarray(b))
        rows.append((k, "same" if ok else "DIFFERS", f"{a} vs {b}"))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ens", required=True, help="ensemble directory holding chain_rNNN.npz")
    p.add_argument("--skies", type=int, nargs="+", required=True)
    p.add_argument("--workdir", required=True, help="scratch output directory")
    p.add_argument("--strict", action="store_true", help="the strict ensemble (CLNU=30)")
    a = p.parse_args(argv)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [env.get("PYTHONPATH", ""), os.path.join(REPO, "diffcmb"),
         os.path.join(REPO, "scripts", "pipeline")])
    n_bad = 0
    for r in a.skies:
        old_path = os.path.join(a.ens, f"chain_r{r:03d}.npz")
        out = os.path.join(a.workdir, f"r{r:03d}")
        os.makedirs(out, exist_ok=True)
        new_path = os.path.join(out, f"chain_r{r:03d}.npz")
        if not os.path.exists(new_path):
            cmd = [sys.executable, "-u", os.path.join(REPO, "scripts", "pipeline",
                                                     "coverage_ensemble_chain.py")]
            cmd += chain_args(r, out, a.strict)
            log = os.path.join(out, "run.log")
            with open(log, "w") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
            if rc != 0:
                print(f"r{r:03d}: rerun FAILED (exit {rc}); see {log}")
                n_bad += 1
                continue
        rows = compare(np.load(old_path), np.load(new_path))
        bad = [row for row in rows if row[1] == "DIFFERS"]
        n_bad += bool(bad)
        print(f"\nr{r:03d}: {'REPRODUCES' if not bad else 'DOES NOT REPRODUCE'}")
        for k, verdict, detail in rows:
            print(f"  {k:24s} {verdict:22s} {detail}")
    print(f"\nVERDICT: {len(a.skies) - n_bad} of {len(a.skies)} skies reproduce chain 0")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
