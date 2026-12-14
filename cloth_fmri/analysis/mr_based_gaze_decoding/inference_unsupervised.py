import os
import argparse
import json
import traceback
import time

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import deepmreye


# ============================================================
# 1. Configuration
# ============================================================

ROOT_DIR = Path(
    "/gpfs/milgram/project/yildirim/wb338/xnat/"
    "DeepMReye/notebooks/dme_output"
)

OUT_ROOT = ROOT_DIR / "predictions_unsupervised"

TASK_RUNS = {
    "clothCTL": 4,
    "towerLoc": 2
}

TR = 0.8


# ============================================================
# 2. Decode a single functional run
# ============================================================

def decode_run(input_file, output_dir, model, overwrite=False):

    stem = input_file.name.replace(".nii.gz", "")

    npz_file = output_dir / f"{stem}_gaze.npz"
    tsv_file = output_dir / f"{stem}_gaze_mean.tsv"

    qa_dir = output_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    qa_file = qa_dir / f"{stem}_qa.png"

    # Skip successfully completed runs
    if (
        npz_file.exists()
        and tsv_file.exists()
        and qa_file.exists()
        and not overwrite
    ):

        with np.load(npz_file, allow_pickle=False) as previous:
            confidence = float(previous["confidence"])
            n_tr = int(previous["gaze"].shape[0])
            units = str(previous["units"])

        print(f"[SKIP] {stem}", flush=True)

        return {
            "input_file": str(input_file),
            "status": "skipped",
            "n_tr": n_tr,
            "confidence": (
                confidence if np.isfinite(confidence) else None
            ),
            "units": units
        }

    start_time = time.time()

    print(f"\n[PROCESSING] {stem}", flush=True)

    # --------------------------------------------------------
    # DeepMReye 2.0 inference
    # --------------------------------------------------------

    result = deepmreye.decode(
        str(input_file),
        model=model,
        qa_png=str(qa_file),
        tr=TR
    )

    gaze = np.asarray(result["gaze"])

    gaze_left = np.asarray(result["gaze_left"])
    gaze_right = np.asarray(result["gaze_right"])

    confidence = float(result["confidence"])

    units = str(result["units"])
    tr = float(result["tr"])

    # --------------------------------------------------------
    # Validate predictions
    # --------------------------------------------------------

    if (
        gaze.ndim != 3
        or gaze.shape[1:] != (10, 2)
        or len(gaze) == 0
    ):
        raise ValueError(
            f"Unexpected gaze shape: {gaze.shape}"
        )

    if not np.isfinite(gaze).all():
        raise ValueError(
            f"Non-finite gaze predictions: {stem}"
        )

    n_tr = gaze.shape[0]

    # --------------------------------------------------------
    # Average ten gaze predictions within each TR
    # --------------------------------------------------------

    # Original shape: [T, 10, 2]
    # Averaged shape: [T, 2]

    gaze_mean = gaze.mean(axis=1)

    # --------------------------------------------------------
    # Save full-resolution gaze predictions
    # --------------------------------------------------------

    np.savez_compressed(
        npz_file,

        gaze=gaze,
        gaze_mean=gaze_mean,

        gaze_left=gaze_left,
        gaze_right=gaze_right,

        confidence=confidence,

        volume_index=np.arange(n_tr),

        tr=tr,
        units=units,

        model_version=str(deepmreye.__version__)
    )

    # --------------------------------------------------------
    # Save TR-averaged gaze as TSV
    # --------------------------------------------------------

    df = pd.DataFrame({

        "volume_index": np.arange(n_tr),

        "gaze_x_mean": gaze_mean[:, 0],
        "gaze_y_mean": gaze_mean[:, 1],

        "gaze_units": units

    })

    df.to_csv(
        tsv_file,
        sep="\t",
        index=False
    )

    elapsed = time.time() - start_time

    print(f"[DONE] {stem}", flush=True)
    print(f"  Gaze shape: {gaze.shape}", flush=True)
    print(f"  Number of TRs: {n_tr}", flush=True)
    print(f"  Confidence: {confidence:.4f}", flush=True)
    print(f"  Units: {units}", flush=True)
    print(f"  Runtime: {elapsed:.1f} seconds", flush=True)

    return {

        "input_file": str(input_file),
        "npz_file": str(npz_file),
        "tsv_file": str(tsv_file),
        "qa_file": str(qa_file),

        "status": "success",

        "n_tr": n_tr,
        "gaze_shape": list(gaze.shape),

        "confidence": (
            confidence if np.isfinite(confidence) else None
        ),
        "units": units,
        "tr": tr,

        "runtime_seconds": elapsed

    }


# ============================================================
# 3. Process one participant
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        required=True,
        help="Participant ID, e.g., 09 or sub-09"
    )

    parser.add_argument(
        "--task",
        default=None,
        choices=list(TASK_RUNS),
        help="Optionally process only one task"
    )

    parser.add_argument(
        "--run",
        type=int,
        default=None,
        help="Optionally process only one run"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    subject = f"sub-{int(args.subject.replace('sub-', '')):02d}"

    input_dir = ROOT_DIR / subject
    output_dir = OUT_ROOT / subject

    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print(f"Subject: {subject}", flush=True)
    print(f"Input directory: {input_dir}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    print(f"DeepMReye version: {deepmreye.__version__}", flush=True)
    print("=" * 70, flush=True)

    # Load the pretrained model only once per participant
    model = deepmreye.load_model()

    print(f"Model: {model}", flush=True)

    manifest = {

        "subject": subject,

        "model": "DeepMReye/deepmreye-unsupervised",
        "version": str(deepmreye.__version__),

        "units": model.units,
        "tr": TR,

        "started_at": datetime.now().isoformat(),

        "runs": []

    }

    manifest_file = output_dir / "inference_manifest.json"

    # --------------------------------------------------------
    # Loop through tasks and runs
    # --------------------------------------------------------

    for task, n_runs in TASK_RUNS.items():

        if args.task is not None and task != args.task:
            continue

        for run in range(1, n_runs + 1):

            if args.run is not None and run != args.run:
                continue

            filename = (
                f"{subject}_task-{task}_run-{run}"
                "_space-T1w_desc-preproc_bold.nii.gz"
            )

            input_file = input_dir / filename

            if not input_file.exists():

                print(
                    f"[MISSING] {input_file}",
                    flush=True
                )

                record = {
                    "input_file": str(input_file),
                    "status": "missing"
                }

            else:

                try:

                    record = decode_run(
                        input_file,
                        output_dir,
                        model=model,
                        overwrite=args.overwrite
                    )

                except Exception as e:

                    print(
                        f"[FAILED] {filename}: {e}",
                        flush=True
                    )

                    traceback.print_exc()

                    record = {
                        "input_file": str(input_file),
                        "status": "failed",
                        "error": str(e)
                    }

            record["task"] = task
            record["run"] = run

            manifest["runs"].append(record)

            # Update manifest after every run
            with open(manifest_file, "w") as f:
                json.dump(manifest, f, indent=4, allow_nan=False)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    manifest["finished_at"] = datetime.now().isoformat()

    records = manifest["runs"]

    n_success = sum(
        r["status"] == "success" for r in records
    )

    n_skipped = sum(
        r["status"] == "skipped" for r in records
    )

    n_missing = sum(
        r["status"] == "missing" for r in records
    )

    n_failed = sum(
        r["status"] == "failed" for r in records
    )

    manifest["summary"] = {
        "success": n_success,
        "skipped": n_skipped,
        "missing": n_missing,
        "failed": n_failed
    }

    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=4, allow_nan=False)

    print("\n" + "=" * 70, flush=True)
    print(f"Finished: {subject}", flush=True)
    print(f"Successful runs: {n_success}", flush=True)
    print(f"Skipped runs: {n_skipped}", flush=True)
    print(f"Missing runs: {n_missing}", flush=True)
    print(f"Failed runs: {n_failed}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print("=" * 70, flush=True)

    if n_failed > 0 or n_missing > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
