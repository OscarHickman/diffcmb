#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,cosma7-shm,bluefield1,dine2
#SBATCH --exclude=mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --array=0-3
#SBATCH -J p7bndcny
#SBATCH -o /cosma8/data/dp004/dc-hick2/diffcmb_coldreview/logs/canary_band_s015_%A_%a.out
#SBATCH -e /cosma8/data/dp004/dc-hick2/diffcmb_coldreview/logs/canary_band_s015_%A_%a.err
# Optional dependency template (submit only after explicit user approval):
#   sbatch --dependency=afterok:<jobid> scripts/slurm/submit_canary_band_rescale_s015.slurm
#
# ROADMAP Decision 1 canary (2026-12-09): tests the band-shared phi-rescale move
# (--phi_rescale_move --phi_rescale_mode band --phi_rescale_proposal_scale 0.15)
# at strict A_phi = 1, noisesig = 30, nu = 30, 400 burnin + 3600 samples, on the
# exact two stubborn scale-0.03 trap skies from harvest 12521601 plus one healthy
# control sky per geometry:
#   array 0 -> masked  r003 (+1.71 trap in mv2s03)
#   array 1 -> masked  r000 (healthy control)
#   array 2 -> nomask  r031 (+0.93 trap in mv2s03)
#   array 3 -> nomask  r000 (healthy control)
# Writes to isolated *_mv2band015_rescale directories (never touches existing ensembles).
# 2026-12-10 (job-rules pass): outputs and logs moved to /cosma8 (/cosma8/data/dp004/dc-hick2/diffcmb_coldreview); the chains read no
# /cosma5 file (sky simulated from seeds, mask from data/ under /cosma/apps), so the /cosma8
# durham nodes are listed and mad02 (black-hole node 2026-11-06) excluded; job name p7bndcny;
# TF interop threads 1 so threads stay within SLURM_CPUS_PER_TASK; checkpoints every 200.

set -euo pipefail

REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
D=/cosma8/data/dp004/dc-hick2/diffcmb_coldreview
[ -w "$D" ] || { echo "REFUSED: $D not writable on $(hostname)"; exit 3; }
cd "$REPO_DIR"

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    REAL=3
    OUT="$D/ens_realsky_l64_A1_n30_nu30_strict_mv2band015_rescale"
    GEOM=(--mask_file data/planck_common_mask_int_ns64.fits --beam_fwhm_arcmin 5 --noise_ecliptic_amp 0.5)
    ;;
  1)
    REAL=0
    OUT="$D/ens_realsky_l64_A1_n30_nu30_strict_mv2band015_rescale"
    GEOM=(--mask_file data/planck_common_mask_int_ns64.fits --beam_fwhm_arcmin 5 --noise_ecliptic_amp 0.5)
    ;;
  2)
    REAL=31
    OUT="$D/ens_realsky_l64_A1_n30_nu30_strict_nomask_mv2band015_rescale"
    GEOM=(--beam_fwhm_arcmin 5 --noise_ecliptic_amp 0.5)
    ;;
  3)
    REAL=0
    OUT="$D/ens_realsky_l64_A1_n30_nu30_strict_nomask_mv2band015_rescale"
    GEOM=(--beam_fwhm_arcmin 5 --noise_ecliptic_amp 0.5)
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"
export TMPDIR="/tmp/dc-hick2-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"
export PYTHONPATH="${PYTHONPATH:-}:${REPO_DIR}/diffcmb"

NT="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" DUCC0_NUM_THREADS="$NT"
export RAYON_NUM_THREADS="$NT" NUMBA_NUM_THREADS="$NT"
export TF_NUM_INTRAOP_THREADS="$NT" TF_NUM_INTEROP_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TF_ENABLE_ONEDNN_OPTS=0

echo "Canary task ${SLURM_ARRAY_TASK_ID}: realization=${REAL} -> ${OUT}"
.venv/bin/python -u scripts/pipeline/coverage_ensemble_chain.py \
    --realization "${REAL}" --lmax 64 --nside 64 \
    --n_burnin 400 --n_samples 3600 --n_lfs 10 --phi_n_lfs 240 \
    --phi_mass_matrix prior --noisesig 30 --phi_amplitude 1 \
    --lensing_operator exact --fiducial corrected \
    --cl_phiphi_prior_nu 30 --cl_prior_nu 30 --cl_init map \
    --phi_rescale_move --phi_rescale_mode band --phi_rescale_proposal_scale 0.15 \
    --outdir "$OUT" --checkpoint_every 200 "${GEOM[@]}"
