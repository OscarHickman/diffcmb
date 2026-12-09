#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH -J hv_s03
#SBATCH -o logs/harvest_rescale_s03_%j.out
#SBATCH -e logs/harvest_rescale_s03_%j.err
# ROADMAP decision 1 (2026-12-08): harvest of the TUNED fixed phi-rescale-move run at A_phi = 1,
# proposal scale 0.03 (accept ~37%; the 0.1 run 12460907/08 accepted 0.35%, harvest 12480076).
# Masked r000-r007 = 12480090; no-mask r000-r031 = 12480091 (r012/r013/r018 NODE_FAIL, rerun as
# 12480150); outputs *_mv2s03_rescale. Copy of submit_harvest_rescale.slurm, with:
#   1. refuse unless all 40 chains exist, hold 3600 samples, are strict nu = 30 on both
#      spectra, used the fixed move (phi_rescale_move_version 2) AND proposal scale 0.03;
#   2. the trap verdict: diagnose_phi_runaway.py on both, paired sky by sky with the
#      no-move runs (1/8 masked and 4 runaways + 2 frozen of 32 no-mask without the move),
#      then again paired with the near-inert scale-0.1 run (0 runaways, 1 + 3 frozen);
#   3. strict SBC of both spectra (full chain, second half, thin 50) per directory;
#   4. field ranks and the joint-likelihood SBC per directory.
# The 2026-10-19 real-sky harvest of 48 chains took 8 min, so 2 h is ample.
# Dependency template (only with the user's yes):
#   sbatch --dependency=afterany:<chain job ids> --kill-on-invalid-dep=yes scripts/slurm/submit_harvest_rescale_s03.slurm
# Not dine2: results/analysis is a symlink into /cosma5.
set -u
REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
cd $REPO_DIR
mkdir -p logs
export TMPDIR="/tmp/dc-hick2-${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/diffcmb
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT RAYON_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT
export DUCC0_NUM_THREADS=$NT TF_NUM_INTRAOP_THREADS=$NT TF_NUM_INTEROP_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
A=results/analysis/ens_realsky_l64_A1_n30
MASKED=${A}_nu30_strict_mv2s03_rescale
NOMASK=${A}_nu30_strict_nomask_mv2s03_rescale
INERT_MASKED=${A}_nu30_strict_mv2_rescale
INERT_NOMASK=${A}_nu30_strict_nomask_mv2_rescale
BASE_MASKED=${A}_nu30_strict
BASE_NOMASK=${A}_nu30_strict_nomask

echo "================ 1. completeness guard ================"
.venv/bin/python - $MASKED 8 $NOMASK 32 <<'PY' || { echo "GUARD FAILED: not harvesting"; exit 1; }
import sys, numpy as np
bad = []
for indir, n in ((sys.argv[1], int(sys.argv[2])), (sys.argv[3], int(sys.argv[4]))):
    for r in range(n):
        f = f"{indir}/chain_r{r:03d}.npz"
        try:
            d = np.load(f)
        except OSError:
            bad.append(f"{f}: missing"); continue
        if d["alm_samples"].shape[0] != 3600:
            bad.append(f"{f}: {d['alm_samples'].shape[0]} samples")
        if not (np.isclose(float(d["cl_prior_nu"]), 30) and np.isclose(float(d["cl_phiphi_prior_nu"]), 30)):
            bad.append(f"{f}: not strict nu = 30")
        ver = int(d["phi_rescale_move_version"]) if "phi_rescale_move_version" in d.files else 1
        if "phi_rescale_move" not in d.files or not bool(d["phi_rescale_move"]) or ver != 2:
            bad.append(f"{f}: not the fixed rescale move")
        if "phi_rescale_proposal_scale" not in d.files or not np.isclose(float(d["phi_rescale_proposal_scale"]), 0.03):
            bad.append(f"{f}: proposal scale is not 0.03")
print("\n".join(bad) if bad else "all 40 fixed-move (scale 0.03) strict chains complete")
sys.exit(1 if bad else 0)
PY
grep -l Traceback logs/ens_realsky_l64_12480090_*.err logs/ens_realsky_l64_12480091_*.err logs/ens_realsky_l64_12480150_*.err 2>/dev/null \
  && echo "WARNING: a task logged a traceback (read it; a post-save phi-calibration raise keeps the chain)"

rc=0
run() { "$@" || { echo "FAILED ($?): $*"; rc=1; }; }
echo "================ 2. trap verdict, paired with the no-move runs ================"
run .venv/bin/python -u scripts/diagnostics/diagnose_phi_runaway.py $MASKED $NOMASK \
    --baseline $BASE_MASKED $BASE_NOMASK
echo "---------------- paired with the near-inert scale-0.1 run ----------------"
run .venv/bin/python -u scripts/diagnostics/diagnose_phi_runaway.py $MASKED $NOMASK \
    --baseline $INERT_MASKED $INERT_NOMASK
for D in $MASKED $NOMASK; do
  echo "================ 3. strict spectrum SBC: $D ================"
  run .venv/bin/python -u scripts/calibration/strict_sbc_ranks.py --indir $D --thin 20 \
      --out $D/strict_sbc_ranks_thin20.npz
  echo "---------------- second half ----------------"
  run .venv/bin/python -u scripts/calibration/strict_sbc_ranks.py --indir $D --thin 10 --burn_frac 0.5 \
      --out $D/strict_sbc_ranks_thin10_half2.npz
  echo "---------------- thin 50 ----------------"
  run .venv/bin/python -u scripts/calibration/strict_sbc_ranks.py --indir $D --thin 50 \
      --out $D/strict_sbc_ranks_thin50.npz
  echo "================ 4. field ranks and joint-likelihood SBC: $D ================"
  run .venv/bin/python -u scripts/calibration/aggregate_coverage_ranks.py --indir $D --thin 10 \
      --out $D/coverage_ranks_thin10.npz
  run .venv/bin/python -u scripts/calibration/sbc_joint_likelihood.py --indir $D --thin 40 \
      --out $D/sbc_joint_likelihood_thin40.npz
done
echo "Exited with status $rc"
exit $rc
