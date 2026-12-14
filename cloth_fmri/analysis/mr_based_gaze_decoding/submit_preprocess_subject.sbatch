#!/bin/bash
#SBATCH --job-name=dme_preproc
#SBATCH --partition=psych_week
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=dme_preproc_%j.out
#SBATCH --error=dme_preproc_%j.err

set -euo pipefail

# Usage from the directory containing functional_data/ and these scripts:
# sbatch submit_preprocess_subject.sbatch sub-07
SUBJECT="${1:?Usage: sbatch submit_preprocess_subject.sbatch sub-07 [project_directory]}"
PROJECT_DIR="${2:-${SLURM_SUBMIT_DIR:?Submit this script with sbatch}}"
cd "$PROJECT_DIR"
PROJECT_DIR="$PWD"
PYTHON="${DME_PYTHON:-/home/wb338/.conda/envs/deepmreye/bin/python}"

[[ -x "$PYTHON" ]] || { echo "ERROR: Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$PROJECT_DIR/preprocess_subject.py" ]] || { echo "ERROR: Missing preprocess_subject.py in $PROJECT_DIR" >&2; exit 1; }
[[ -d "$PROJECT_DIR/functional_data/$SUBJECT" ]] || { echo "ERROR: Missing functional_data/$SUBJECT under $PROJECT_DIR" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTEROP_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "Preprocessing $SUBJECT on $(hostname); project=$PROJECT_DIR; job=${SLURM_JOB_ID:-NA}"
"$PYTHON" -u "$PROJECT_DIR/preprocess_subject.py" \
    --input-root "$PROJECT_DIR/functional_data" \
    --output-root "$PROJECT_DIR/dme_output" \
    --subject "$SUBJECT"

echo "Completed preprocessing for $SUBJECT"
