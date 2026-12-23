#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,cosma7-shm
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH -J p7figrst
#SBATCH -o /cosma5/data/durham/dc-hick2/diffcmb/logs/%x_%j.out
#SBATCH -e /cosma5/data/durham/dc-hick2/diffcmb/logs/%x_%j.err
# #SBATCH --dependency=afterok:<jobid>   (template only; nothing to wait for)
#
# Fix pass 2026-12-21 (ROADMAP "Style and science-fix follow-ups"): rebuild the paper figures
# that read the full chains after the restyle of scripts/paper/ (house palette in
# paper_style.py, dotted uniform line in Fig. 2, solid grey unity line and truth-scatter
# style in Fig. 4, grey lensing-blind markers in Fig. 3, block colours in Fig. A1a-c).
# Plotted values do not change. Same commands and arguments as the Makefile's `figures`
# target, but every PDF goes to a job-private directory on /cosma5, NOT into the paper:
# the paper's PDFs are cropped after generation, so they are cropped and checked by hand
# before being copied into papers/7_DiffCMB/plots/.
# Reads the strict and flat nu = 30 ensembles on /cosma5 (results/analysis is a symlink
# into /cosma5), so it needs a node that mounts /cosma5; the logs are on /cosma5 too.
# Dry run (prints the commands, runs nothing): DRYRUN=1 bash scripts/slurm/submit_fig_restyle_chain.slurm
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
STRICT_ENSEMBLE=results/analysis/ens_exact_l64_A3000_n30_nu30_strict
OUT="/cosma5/data/durham/dc-hick2/diffcmb/logs/p7figrst_${JOBTAG}"
for d in "$ENSEMBLE" "$STRICT_ENSEMBLE"; do
    if [ ! -f "$d/chain_r047.npz" ]; then
        echo "ERROR: $d not readable on $(hostname) (needs /cosma5)" >&2
        exit 2
    fi
done
[ -z "$RUN" ] && mkdir -p "$OUT"/{figure2,figure3,figure4,appendix}
echo "host $(hostname), commit $(git rev-parse --short HEAD) (+ uncommitted restyle), $NCPU cpus, out $OUT"

rc=0
$RUN $PY scripts/paper/fig1_validation.py --indir "$STRICT_ENSEMBLE" --thin 50 --outdir "$OUT/figure2" || rc=$?
$RUN $PY scripts/paper/fig2_bias_reduction.py --indir "$ENSEMBLE" --outdir "$OUT/figure3" || rc=$?
$RUN $PY scripts/paper/fig3_uncertainty_propagation.py --indir "$ENSEMBLE" --outdir "$OUT/figure4" || rc=$?
$RUN $PY scripts/paper/fig_convergence.py --indir "$ENSEMBLE" --rank_thin 50 --outdir "$OUT/appendix" || rc=$?
if [ "$rc" -eq 0 ]; then
    echo "VERDICT: figures 2, 3, 4 and A1a-c rebuilt in $OUT"
else
    echo "VERDICT: a figure script failed (status $rc)"
fi
echo "Exited with status $rc"
exit $rc
