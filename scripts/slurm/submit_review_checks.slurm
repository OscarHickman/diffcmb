#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH -J rv_chk
#SBATCH -o logs/review_checks_%j.out
#SBATCH -e logs/review_checks_%j.err
# Cold review of 2026-12-09 (papers/7_DiffCMB/reviews/coldreview_2026-12-09.md): the checks
# that need every chain of the two A_phi = 3000 ensembles. Analysis only: no sampling, and
# nothing is written under papers/ (every figure script gets an --outdir in results/).
#   1. review_chain_checks.py on the flat-prior ensemble (_nu30_long: figures 2, 4, 5, 6, A1)
#      and the strict one (_nu30_strict: figure 3, figure 7's reference):
#      F2 per-mode z by L bin; W9 m = 0 residual; S2 C_l^TT x (C_L^phiphi, S^phi_L) with an
#      autocorrelation-aware null.
#   2. F3: figure 3's strict SBC re-run at thin 150 and 300 (24 and 12 rank draws, at or
#      below the measured ESS), to see whether the verdicts move when draws are near-independent.
#   3. F3: figure A1's convergence diagnostics on the strict ensemble (the review could not
#      tell which ensemble A1 shows; it is _nu30_long).
# Each chain is ~190 MB on /cosma5; each step reads an ensemble once (~9 GB), five reads in all.
# Dependency template (only with the user's yes):
#   sbatch --dependency=afterany:<job id> --kill-on-invalid-dep=yes scripts/slurm/submit_review_checks.slurm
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
export MPLBACKEND=Agg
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
step $PY scripts/diagnostics/review_chain_checks.py --indir $LONG --out $OUT/chain_checks_long.npz
step $PY scripts/diagnostics/review_chain_checks.py --indir $STRICT --out $OUT/chain_checks_strict.npz
step $PY scripts/paper/fig1_validation.py --indir $STRICT --thin 150 --outdir $OUT/fig3_strict_thin150
step $PY scripts/paper/fig1_validation.py --indir $STRICT --thin 300 --outdir $OUT/fig3_strict_thin300
step $PY scripts/paper/fig_convergence.py --indir $STRICT --rank_thin 50 --outdir $OUT/convergence_strict
echo
if [ $fail -eq 0 ]; then echo "VERDICT: all review checks ran"; else echo "VERDICT: at least one step failed (see above)"; fi
rm -rf "$TMPDIR"
exit $fail
