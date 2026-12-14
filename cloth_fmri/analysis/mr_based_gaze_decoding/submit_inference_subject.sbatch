#!/bin/bash
#SBATCH --job-name=dme_infer
#SBATCH --partition=psych_week
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=dme_infer_%j.out
#SBATCH --error=dme_infer_%j.err

set -euo pipefail

# Usage from the directory containing functional_data/ and these scripts:
# sbatch submit_inference_subject.sbatch sub-07
SUBJECT="${1:?Usage: sbatch submit_inference_subject.sbatch sub-07 [project_directory]}"
PROJECT_DIR="${2:-${SLURM_SUBMIT_DIR:?Submit this script with sbatch}}"
cd "$PROJECT_DIR"
PROJECT_DIR="$PWD"
PYTHON="${DME_PYTHON:-/home/wb338/.conda/envs/deepmreye/bin/python}"
WEIGHTS="${DME_WEIGHTS:-$PROJECT_DIR/model_weights/datasets_1to6.h5}"

[[ -x "$PYTHON" ]] || { echo "ERROR: Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$PROJECT_DIR/infer_subject.py" ]] || { echo "ERROR: Missing infer_subject.py in $PROJECT_DIR" >&2; exit 1; }
[[ -d "$PROJECT_DIR/functional_data/$SUBJECT" ]] || { echo "ERROR: Missing functional_data/$SUBJECT under $PROJECT_DIR" >&2; exit 1; }
[[ -s "$WEIGHTS" ]] || { echo "ERROR: Missing or empty weights file: $WEIGHTS" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTEROP_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "Inferring $SUBJECT on $(hostname); project=$PROJECT_DIR; job=${SLURM_JOB_ID:-NA}"
"$PYTHON" -u "$PROJECT_DIR/infer_subject.py" \
    --input-root "$PROJECT_DIR/functional_data" \
    --output-root "$PROJECT_DIR/dme_output" \
    --subject "$SUBJECT" \
    --weights "$WEIGHTS" \
    --batch-size 16

echo "Completed inference for $SUBJECT"
