#!/usr/bin/env python3
"""DeepMReye 0.4 inference for one subject, directly from extracted eye arrays."""
import argparse
import csv
import importlib.metadata
import json
import pickle
import uuid
from pathlib import Path

import numpy as np


def atomic_write(path, writer, binary=False):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
        with temporary.open("wb" if binary else "w", **kwargs) as handle:
            writer(handle)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_manifest(path, manifest):
    atomic_write(path, lambda handle: json.dump(manifest, handle, indent=2))


def load_eye_array(path):
    # Read only trusted pickle files produced by your own preprocessing jobs.
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, np.ndarray) or value.ndim != 4:
        raise ValueError(f"Expected an (X,Y,Z,T) NumPy array: {path}")
    if value.dtype.kind not in "fiu" or min(value.shape) < 1 or value.shape[3] < 2:
        raise ValueError(f"Invalid dtype/shape {value.dtype}/{value.shape}: {path}")
    value = np.array(value, dtype=np.float32, copy=True)
    if not np.isfinite(value).all() or not np.any(value != 0):
        raise ValueError(f"Eye array contains nonfinite values or is all zero: {path}")
    if not np.any(np.ptp(value, axis=3) > 0):
        raise ValueError(f"No temporal variation in any eye voxel: {path}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-only", action="store_true",
                        help="Check inputs and eye arrays without importing TensorFlow or predicting.")
    args = parser.parse_args()
    subject = args.subject if args.subject.startswith("sub-") else "sub-" + args.subject
    if Path(subject).name != subject or subject == "sub-":
        parser.error("--subject must be an ID such as sub-21 or 21")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    source = args.input_root.expanduser().resolve() / subject
    output_root = args.output_root.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Missing subject input directory: {source}")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty pretrained weights: {weights}")
    bold_files = sorted(path for path in source.glob("*space-T1w_desc-preproc_bold.nii.gz")
                        if path.is_file())
    if not bold_files:
        raise FileNotFoundError(f"No matching T1w-space BOLD files directly under {source}")

    runs, missing = [], []
    for bold in bold_files:
        stem = bold.name.removesuffix(".nii.gz")
        mask = output_root / subject / f"mask_{stem}.p"
        if not mask.is_file() or mask.stat().st_size == 0:
            missing.append(str(mask))
        runs.append({"run_name": stem, "input_bold": str(bold), "mask": str(mask)})
    if missing:
        raise FileNotFoundError(
            "Preprocessing is incomplete. Missing/empty extracted eye arrays:\n  "
            + "\n  ".join(missing)
            + "\nFinish the preprocessing job first; creating an empty directory will not fix this."
        )

    spatial_shape = None
    for index, record in enumerate(runs, start=1):
        array = load_eye_array(Path(record["mask"]))
        if spatial_shape is None:
            spatial_shape = array.shape[:3]
        if array.shape[:3] != spatial_shape:
            raise ValueError(f"Inconsistent spatial shape in {record['mask']}: {array.shape}")
        record["mask_shape"] = list(array.shape)
        record["n_volumes"] = int(array.shape[3])
        print(f"CHECK [{index}/{len(runs)}] {record['run_name']}: {array.shape}", flush=True)
        del array
    if args.check_only:
        print(f"CHECK PASSED: {subject}, {len(runs)} runs. Model/weights loading was not tested.", flush=True)
        return

    destination = output_root / "predictions" / subject
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "inference_manifest.json"
    manifest = {
        "subject": subject, "status": "running", "weights": str(weights),
        "expected_runs": len(runs), "runs": [], "no_eye_tracking_labels": True,
        "volume_index": "Zero-based index in each input BOLD run; no volumes removed.",
        "coordinate_semantics": "Pretrained model outputs; no participant-specific calibration performed.",
        "euc_pred_semantics": "Network-predicted error, not measured error or a confidence probability.",
        "tsv_semantics": "Arithmetic means across sub-TR model outputs for each volume; no timestamps assigned.",
    }
    save_manifest(manifest_path, manifest)
    try:
        # Import only after verifying all subject-specific inputs.
        from deepmreye import architecture, preprocess
        from deepmreye.util import model_opts

        manifest["deepmreye_version"] = importlib.metadata.version("deepmreye")
        opts = model_opts.get_opts()
        training_model, model = architecture.create_standard_model(tuple(spatial_shape) + (1,), opts)
        model.load_weights(str(weights))
        del training_model
        print(f"Loaded weights; predicting {subject} ({len(runs)} runs).", flush=True)

        for index, record in enumerate(runs, start=1):
            array = load_eye_array(Path(record["mask"]))
            if list(array.shape) != record["mask_shape"]:
                raise ValueError(f"Eye array shape changed since preflight: {record['mask']}")
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized = preprocess.normalize_img(array)
            if not np.isfinite(normalized).all() or not np.any(normalized != 0):
                raise ValueError(f"Normalization produced invalid/all-zero data: {record['mask']}")
            X = np.ascontiguousarray(np.moveaxis(normalized, -1, 0)[..., None], dtype=np.float32)
            print(f"PREDICT [{index}/{len(runs)}] {record['run_name']}: {X.shape}", flush=True)
            pred_y, euc_pred = model.predict(X, batch_size=args.batch_size, verbose=0)
            pred_y, euc_pred = np.asarray(pred_y), np.asarray(euc_pred)
            expected_y = (record["n_volumes"], opts["inner_timesteps"], 2)
            if pred_y.shape != expected_y or euc_pred.shape != expected_y[:2]:
                raise ValueError(f"Unexpected prediction shapes: {pred_y.shape}, {euc_pred.shape}")
            if not np.isfinite(pred_y).all() or not np.isfinite(euc_pred).all():
                raise ValueError(f"Nonfinite model predictions: {record['run_name']}")

            npz_path = destination / (record["run_name"] + "_gaze.npz")
            tsv_path = destination / (record["run_name"] + "_gaze_mean.tsv")
            atomic_write(npz_path, lambda handle: np.savez_compressed(
                handle, pred_y=pred_y, euc_pred=euc_pred), binary=True)
            means, errors = pred_y.mean(axis=1), euc_pred.mean(axis=1)

            def write_tsv(handle):
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                writer.writerow(["volume_index", "gaze_x_mean", "gaze_y_mean", "estimated_error_mean"])
                for volume, ((x, y), error) in enumerate(zip(means, errors)):
                    writer.writerow([volume, float(x), float(y), float(error)])

            atomic_write(tsv_path, write_tsv)
            record.update(prediction_shape=list(pred_y.shape), estimated_error_shape=list(euc_pred.shape),
                          predictions=str(npz_path), volume_means=str(tsv_path))
            manifest["runs"].append(record)
            save_manifest(manifest_path, manifest)
            del array, normalized, X, pred_y, euc_pred
        manifest["status"] = "complete"
        save_manifest(manifest_path, manifest)
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        save_manifest(manifest_path, manifest)
        raise
    print(f"FINISHED {subject}: {len(runs)} runs. Results: {destination}", flush=True)


if __name__ == "__main__":
    main()
