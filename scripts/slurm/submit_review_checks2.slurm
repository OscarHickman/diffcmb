#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,bluefield1
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH -J p7rvchk2
#SBATCH -o /cosma5/data/durham/dc-hick2/diffcmb/logs/review_checks2_%j.out
#SBATCH -e /cosma5/data/durham/dc-hick2/diffcmb/logs/review_checks2_%j.err
# Cold review 2026-12-09, second analysis pass (ROADMAP -> Cold review 2026-12-09). Analysis of
# existing chains only: no sampling, nothing written under papers/.
#   A1 a  review_phi_bin_checks.py: where the strict phi [30,60) failure comes from (per sky,
#         strict vs flat-prior ensemble on the same phi truths), plus the per-sky low-L phi ESS
#         that picks the skies for the several-chains run (A3).
#   A4    the same script: rms(posterior-mean phi - truth) / QE+prior scatter per bin.
#   A5    figure 4(c)'s expectation band with the effective noise calibrated on the strict
#         ensemble's chains instead of the chains under test, then figure 4's z read against it
#         (figure PDFs to results/, not to the paper).
# Reads ~9 GB per ensemble from /cosma5 (each chain once per step; three reads in all).
# Dependency template (only with the user's yes):
#   sbatch --dependency=afterany:<job id> --kill-on-invalid-dep=yes scripts/slurm/submit_review_checks2.slurm
# /cosma5 partitions only (results/analysis is a symlink into /cosma5); mad01 lacks /cosma5,
# mad02 was a black-hole node on 2026-11-06, so cosma7-shm (mad01, mad02 only) is not listed.
# Logs and outputs on /cosma5 (the project's data area), nothing on /cosma/apps (98 % of quota).
# One job touching /cosma5; it reads each chain file once per step, 3 steps (~27 GB in all).
set -u
REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
cd $REPO_DIR
export TMPDIR="/tmp/dc-hick2-${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/diffcmb:$(pwd)/scripts
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT RAYON_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT
export DUCC0_NUM_THREADS=$NT TF_NUM_INTRAOP_THREADS=$NT TF_NUM_INTEROP_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
PY=$REPO_DIR/.venv/bin/python
A=results/analysis
LONG=$A/ens_exact_l64_A3000_n30_nu30_long
STRICT=$A/ens_exact_l64_A3000_n30_nu30_strict
OUT=$A/review_20261209
mkdir -p $OUT
for d in $LONG $STRICT; do
    n=$(ls $d/chain_r0[0-4][0-9].npz 2>/dev/null | wc -l)
    [ "$n" -eq 48 ] || { echo "REFUSED: $d holds $n chains, expected 48"; exit 1; }
done
fail=0
step() { echo; echo "##### $*"; "$@" || { echo "STEP FAILED: $*"; fail=1; }; }
step $PY scripts/diagnostics/review_phi_bin_checks.py --strict $STRICT --flat $LONG \
    --qe $A/qe_noise_validation_exact_A3000_n30.npz --out $OUT/phi_bin_checks.npz
step $PY scripts/calibration/expected_aware_bias_flat_prior.py --indir $LONG \
    --noise_from $STRICT --out_name expected_aware_bias_strictnoise.npz
step $PY scripts/paper/fig2_bias_reduction.py --indir $LONG \
    --expected_file expected_aware_bias_strictnoise.npz --outdir $OUT/fig4_strictnoise
echo
if [ $fail -eq 0 ]; then echo "VERDICT: all review checks ran"; else echo "VERDICT: at least one step failed (see above)"; fi
rm -rf "$TMPDIR"
exit $fail
