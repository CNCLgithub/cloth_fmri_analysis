#!/bin/bash

#SBATCH --job-name=dme_unsup
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=1-30
#SBATCH --output=logs/dme_unsup_%A_%a.out
#SBATCH --error=logs/dme_unsup_%A_%a.err

set -euo pipefail

# ============================================================
# 1. Activate environment
# ============================================================

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate deepmreye

# ============================================================
# 2. Paths
# ============================================================

PROJECT_DIR="/gpfs/milgram/project/yildirim/wb338/xnat/DeepMReye/notebooks"

cd "${PROJECT_DIR}"

# Use locally saved pretrained model
export DEEPMREYE_MODEL="${PROJECT_DIR}/dme_output/decoder_unsupervised.npz"

# ============================================================
# 3. Thread configuration
# ============================================================

export CUDA_VISIBLE_DEVICES=""

export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONUNBUFFERED=1
export HDF5_USE_FILE_LOCKING=FALSE

# ============================================================
# 4. Participant ID
# ============================================================

SUBJECT=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")

echo "========================================"
echo "Subject: sub-${SUBJECT}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array ID: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "Start time: $(date)"
echo "========================================"

# ============================================================
# 5. Run inference
# ============================================================

python -u inference_unsupervised.py \
    --subject "${SUBJECT}"

echo "Finished: $(date)"
