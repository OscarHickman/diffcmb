#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,cosma7-shm
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH -J p7figchn
#SBATCH -o /cosma5/data/durham/dc-hick2/diffcmb/logs/%x_%j.out
#SBATCH -e /cosma5/data/durham/dc-hick2/diffcmb/logs/%x_%j.err
# #SBATCH --dependency=afterok:<jobid>   (template only; nothing to wait for)
#
# ROADMAP 1.1: rebuild only the paper figures that need the full chains, with the code of 131923d:
#   Fig. 2   fig_maps.py on chain r000            (A_phi = 3000 phi colour-bar units)
#   Fig. A1  fig_convergence.py on all 48 chains  (+-250 trace_logp range, unclipped split-R-hat)
#   Fig. 5   fig3_uncertainty_propagation.py      (truth-scatter overlay from phi_bin_checks.npz)
# Same commands and arguments as the Makefile's `figures` target; the other figures there were
# rebuilt on the login node and are not touched. Reads the flat nu=30 ensemble on /cosma5
# (results/analysis is a symlink into /cosma5; each chain file is read once per script, about
# 9 GB per pass, 2 passes), so it needs a node that mounts /cosma5: no m8, dine2 or mad01.
# Logs go to /cosma5 too: the m5 nodes do not mount /cosma8, and job 12571715 (2026-12-16) died
# in 2 s on m5004 because its log paths were on /cosma8.
# Writes the PDFs in papers/7_DiffCMB/plots/{figure2,figure5,appendix}/ (overwrites them).
# Dry run (prints the commands, runs nothing): DRYRUN=1 bash scripts/slurm/submit_fig_chain_rebuild.slurm
set -u
REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
cd "$REPO_DIR"
RUN=""
[ "${DRYRUN:-0}" = "1" ] && RUN="echo"
NCPU="${SLURM_CPUS_PER_TASK:-4}"
JOBTAG="${SLURM_JOB_ID:-dryrun}"
export TMPDIR="/tmp/dc-hick2-${JOBTAG}"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU
export RAYON_NUM_THREADS=$NCPU NUMBA_NUM_THREADS=$NCPU
export TF_NUM_INTRAOP_THREADS=$NCPU TF_NUM_INTEROP_THREADS=1 TF_ENABLE_ONEDNN_OPTS=0
export PYTHONPATH=diffcmb:scripts:scripts/paper
PY=.venv/bin/python
ENSEMBLE=results/analysis/ens_exact_l64_A3000_n30_nu30_long

if [ ! -f "$ENSEMBLE/chain_r047.npz" ]; then
    echo "ERROR: $ENSEMBLE not readable on $(hostname) (needs /cosma5)" >&2
    exit 2
fi
echo "host $(hostname), commit $(git rev-parse --short HEAD), $NCPU cpus"

rc=0
$RUN $PY scripts/paper/fig_maps.py --chain "$ENSEMBLE/chain_r000.npz" || rc=$?
$RUN $PY scripts/paper/fig_convergence.py --indir "$ENSEMBLE" --rank_thin 50 || rc=$?
$RUN $PY scripts/paper/fig3_uncertainty_propagation.py --indir "$ENSEMBLE" || rc=$?
if [ "$rc" -eq 0 ]; then
    echo "VERDICT: figures 2, 5 and A1 rebuilt"
else
    echo "VERDICT: a figure script failed (status $rc)"
fi
echo "Exited with status $rc"
exit $rc
