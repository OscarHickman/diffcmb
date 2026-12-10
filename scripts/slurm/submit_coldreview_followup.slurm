#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,bluefield1
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH -J p7follow
#SBATCH -o /cosma8/data/dp004/dc-hick2/diffcmb_coldreview/logs/%x_%j.out
#SBATCH -e /cosma8/data/dp004/dc-hick2/diffcmb_coldreview/logs/%x_%j.err
# Cold review 2026-12-09: the analyses that read jobs 2 and 3 (ROADMAP -> Cold review, A1 b and A3).
# Submit only after the sampling job it reads has finished and every task printed
# "exited with status 0".
#   MODE=almfixed  strict SBC (figure 3's test, thin 50 = 72 rank draws, as the Makefile) of the
#                  a_lm-fixed chains (job 2). Only the phi and C_L^phiphi rows mean anything:
#                  C_l^TT and a_lm are held at / drawn around the truth.
#                  Reads /cosma8 only.
#   MODE=rhat      between-chain R-hat on the several-chains skies (job 3), both ensembles:
#                  chain 0 from the ensemble on /cosma5, c1-c3 from /cosma8.
# Both write under $D/analysis on /cosma8. Partitions: nodes with /cosma5 AND /cosma8 (MODE=rhat
# needs both; one list for both modes): cosma8-shm (mad04-05), -shm2 (ga004, ga006), -shm3
# (mad08-09), -ska (mad07), -ska2 (mad03-05; mad01 excluded, no /cosma5), bluefield1 (b*).
# Dependency template (only with the user's yes):
#   sbatch --dependency=afterany:<job id> --kill-on-invalid-dep=yes --export=ALL,MODE=... this.slurm
set -u
MODE=${MODE:?set MODE=almfixed or rhat}
REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
D=/cosma8/data/dp004/dc-hick2/diffcmb_coldreview
A5=/cosma5/data/durham/dc-hick2/diffcmb/results/analysis
[ -w "$D" ] || { echo "REFUSED: $D not writable on $(hostname)"; exit 3; }
cd $REPO_DIR
export TMPDIR="/tmp/dc-hick2-${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/diffcmb:$(pwd)/scripts
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT RAYON_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT
export DUCC0_NUM_THREADS=$NT TF_NUM_INTRAOP_THREADS=$NT TF_NUM_INTEROP_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
PY=$REPO_DIR/.venv/bin/python
OUT=$D/analysis; mkdir -p $OUT
fail=0
step() { echo; echo "##### $*"; "$@" || { echo "STEP FAILED: $*"; fail=1; }; }
case $MODE in
  almfixed)
    IN=$D/ens_exact_l64_A3000_n30_nu30_strict_almfixed
    n=$(ls $IN/chain_r0[0-4][0-9].npz 2>/dev/null | wc -l)
    [ "$n" -eq 48 ] || { echo "REFUSED: $IN holds $n chains, expected 48"; exit 1; }
    step $PY scripts/paper/fig1_validation.py --indir $IN --thin 50 --outdir $OUT/fig3_almfixed ;;
  rhat)
    for ens in strict long; do
      step $PY scripts/diagnostics/multichain_rhat.py \
          --chain0 $A5/ens_exact_l64_A3000_n30_nu30_${ens} \
          --multi $D/ens_exact_l64_A3000_n30_nu30_${ens}_multichain \
          --out $OUT/multichain_rhat_${ens}.npz
    done ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
echo
if [ $fail -eq 0 ]; then echo "VERDICT: follow-up $MODE ran"; else echo "VERDICT: follow-up $MODE: a step failed"; fi
rm -rf "$TMPDIR"
exit $fail
