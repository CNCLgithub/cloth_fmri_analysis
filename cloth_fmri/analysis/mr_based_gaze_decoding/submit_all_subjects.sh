#!/bin/bash
# Run with bash from the project directory, not with sbatch.
# bash submit_all_subjects.sh inference  -> one inference job per subject
# bash submit_all_subjects.sh both       -> preprocessing then dependent inference per subject
set -euo pipefail

MODE="${1:-inference}"
case "$MODE" in
    inference|both) ;;
    *) echo "Usage: bash submit_all_subjects.sh [inference|both]" >&2; exit 2 ;;
esac

PROJECT_DIR="$PWD"
[[ -d "$PROJECT_DIR/functional_data" ]] || { echo "ERROR: Run from the directory containing functional_data/." >&2; exit 1; }
[[ -f "$PROJECT_DIR/submit_inference_subject.sbatch" ]] || { echo "ERROR: Missing submit_inference_subject.sbatch" >&2; exit 1; }
if [[ "$MODE" == both && ! -f "$PROJECT_DIR/submit_preprocess_subject.sbatch" ]]; then
    echo "ERROR: Missing submit_preprocess_subject.sbatch" >&2
    exit 1
fi
mkdir -p "$PROJECT_DIR/logs"

submitted=0
for subject_dir in "$PROJECT_DIR"/functional_data/sub-*; do
    [[ -d "$subject_dir" ]] || continue
    SUBJECT="${subject_dir##*/}"
    dependency=()
    if [[ "$MODE" == both ]]; then
        receipt=$(sbatch --parsable --chdir="$PROJECT_DIR" \
            --job-name="dme_p_$SUBJECT" \
            --output="$PROJECT_DIR/logs/dme_preproc_${SUBJECT}_%j.out" \
            --error="$PROJECT_DIR/logs/dme_preproc_${SUBJECT}_%j.err" \
            "$PROJECT_DIR/submit_preprocess_subject.sbatch" "$SUBJECT" "$PROJECT_DIR")
        PREPROCESS_JOB_ID="${receipt%%;*}"
        [[ "$PREPROCESS_JOB_ID" =~ ^[0-9]+$ ]] || { echo "ERROR: Unexpected sbatch receipt: $receipt" >&2; exit 1; }
        dependency=(--dependency="afterok:$PREPROCESS_JOB_ID")
        echo "$SUBJECT preprocessing submitted: $PREPROCESS_JOB_ID"
    fi
    sbatch --chdir="$PROJECT_DIR" \
        --job-name="dme_i_$SUBJECT" \
        --output="$PROJECT_DIR/logs/dme_infer_${SUBJECT}_%j.out" \
        --error="$PROJECT_DIR/logs/dme_infer_${SUBJECT}_%j.err" \
        "${dependency[@]}" \
        "$PROJECT_DIR/submit_inference_subject.sbatch" "$SUBJECT" "$PROJECT_DIR"
    submitted=$((submitted + 1))
done

if (( submitted == 0 )); then
    echo "ERROR: No sub-* directories found in functional_data/." >&2
    exit 1
fi
echo "Submitted inference for $submitted subjects (mode=$MODE). Slurm controls concurrency."
