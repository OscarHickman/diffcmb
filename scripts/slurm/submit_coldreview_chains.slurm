#!/bin/bash
#SBATCH -A durham
#SBATCH -p cosma5,cosma8-shm,cosma8-shm2,cosma8-shm3,cosma8-ska,cosma8-ska2,cosma7-shm,bluefield1
#SBATCH --exclude=mad01,mad02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=18:00:00
#SBATCH -J cr_chain
#SBATCH -o logs/cr_chain_%A_%a.out
#SBATCH -e logs/cr_chain_%A_%a.err
# Cold review 2026-12-09 sampling runs (ROADMAP -> Cold review 2026-12-09). Same model, priors,
# sweeps and HMC settings as the two A_phi = 3000 ensembles (submit_ensemble_exact_lmax64.slurm,
# TAG=_nu30_strict / _nu30_long, NU=30, 1000 + 3600 sweeps, ~12.4 h per chain on 8 cores).
#   MODE=almfixed  (A1 b) strict ensemble with a_lm held at the truth (Block 2 off): the strict SBC
#                  of Blocks 3-4 and the lensing operator alone. One task per sky (--array=0-47)
#                  -> ens_exact_l64_A3000_n30_nu30_strict_almfixed/chain_rNNN.npz.
#   MODE=multi     (A3, A7) extra chains on existing skies of ENS=strict|long. SKIES and CHAIN_IDS
#                  are space-separated lists; task i runs sky SKIES[i / n_chain] with chain id
#                  CHAIN_IDS[i % n_chain] (--array=0-<n_sky * n_chain - 1>). Chain 0 is the
#                  existing ensemble chain. Starts: c1 a new independent draw; c2 a new draw with
#                  phi x 2 (power x 4); c3 a new draw with phi x 0.5 and --cl_init data.
#                  -> <ensemble>_multichain/chain_rNNN_c<k>.npz (own directory: readers glob chain_r*).
#   MODE=ns128     (A1 d, only if A1 a-c point at the operator) the strict ensemble at
#                  N_side = 128, same lmax = 64 -> ens_exact_l64_A3000_n30_ns128_nu30_strict.
#                  Run time unknown (4x the pixels): submit --array=0-1 first and read the time.
# Submit: sbatch --array=... --export=ALL,MODE=...[,ENS=...,SKIES="...",CHAIN_IDS="..."] this.slurm
# Dependency template (only with the user's yes):
#   sbatch --dependency=afterany:<job id> --kill-on-invalid-dep=yes ... this.slurm
# /cosma5 partitions only (results/analysis is a symlink into /cosma5); mad01 lacks /cosma5,
# mad02 was a black-hole node on 2026-11-06. 8 cores fits every listed node (bluefield1 32c).
set -u
MODE=${MODE:?set MODE=almfixed, multi or ns128}
REPO_DIR="/cosma/apps/durham/dc-hick2/diffcmb"
cd $REPO_DIR
A=results/analysis
T=${SLURM_ARRAY_TASK_ID:?run as an array task}
COMMON="--lmax 64 --n_burnin 1000 --n_samples 3600 --n_lfs 10 --phi_n_lfs 240
        --phi_mass_matrix prior --noisesig 30 --phi_amplitude 3000
        --lensing_operator exact --fiducial corrected --checkpoint_every 50
        --cl_phiphi_prior_nu 30 --cl_init map"
STRICT_ARGS="--cl_prior_nu 30"
case $MODE in
  almfixed)
    R=$T; NSIDE=64; OUT=$A/ens_exact_l64_A3000_n30_nu30_strict_almfixed
    EXTRA="$STRICT_ARGS --alm_fixed_truth" ;;
  ns128)
    R=$T; NSIDE=128; OUT=$A/ens_exact_l64_A3000_n30_ns128_nu30_strict
    EXTRA="$STRICT_ARGS" ;;
  multi)
    ENS=${ENS:?set ENS=strict or long}
    read -r -a SK <<< "${SKIES:?set SKIES}"
    read -r -a CH <<< "${CHAIN_IDS:?set CHAIN_IDS}"
    NC=${#CH[@]}
    [ $T -lt $(( ${#SK[@]} * NC )) ] || { echo "task $T beyond ${#SK[@]} skies x $NC chains"; exit 2; }
    R=${SK[$(( T / NC ))]}; C=${CH[$(( T % NC ))]}; NSIDE=64
    case $ENS in
      strict) OUT=$A/ens_exact_l64_A3000_n30_nu30_strict_multichain; EXTRA="$STRICT_ARGS" ;;
      long)   OUT=$A/ens_exact_l64_A3000_n30_nu30_long_multichain;   EXTRA="" ;;
      *) echo "unknown ENS=$ENS"; exit 2 ;;
    esac
    case $C in
      1) EXTRA="$EXTRA --chain_id 1" ;;
      2) EXTRA="$EXTRA --chain_id 2 --phi_start_scale 2.0" ;;
      3) EXTRA="$EXTRA --chain_id 3 --phi_start_scale 0.5"
         COMMON=${COMMON/--cl_init map/--cl_init data} ;;
      *) echo "chain id $C: 1, 2 or 3 (0 is the existing ensemble chain)"; exit 2 ;;
    esac ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
mkdir -p logs $OUT
export TMPDIR="/tmp/dc-hick2-${SLURM_JOB_ID}-${T}"; mkdir -p "$TMPDIR"
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)/diffcmb
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT RAYON_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT
export DUCC0_NUM_THREADS=$NT TF_NUM_INTRAOP_THREADS=$NT TF_NUM_INTEROP_THREADS=2
export TF_ENABLE_ONEDNN_OPTS=0
echo "MODE=$MODE realization=$R nside=$NSIDE -> $OUT; extra: $EXTRA"
.venv/bin/python -u scripts/pipeline/coverage_ensemble_chain.py \
    --realization $R --nside $NSIDE $COMMON --outdir $OUT $EXTRA
rc=$?
echo "task $T (realization $R) exited with status $rc"
rm -rf "$TMPDIR"
exit $rc
