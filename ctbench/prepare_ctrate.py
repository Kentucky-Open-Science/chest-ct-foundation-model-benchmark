#!/usr/bin/env python
"""Convert the CT-RATE NIfTI distribution to the file-indexed cache the
benchmark reads.

CT-RATE ships as per-scan NIfTI whose stored values are not Hounsfield units:
each volume carries its own RescaleSlope/RescaleIntercept in the metadata CSV,
and the NIfTI headers themselves have nan scl_* fields. The intercept is NOT
constant across the corpus, so the metadata CSV is required -- assuming a single
value silently corrupts a large minority of volumes.

The conversion is deliberately minimal, matching what the released embeddings
were computed from:

    raw = nib.load(path).get_fdata(dtype=float32)     # (H, W, Z)
    hu  = raw * RescaleSlope + RescaleIntercept       # per-volume, from metadata
    hu  = hu.transpose(2, 0, 1).astype(float16)       # (Z, H, W)
    np.save(out, hu)                                  # no clip, resample or reorient

Per-model preprocessing (windowing, resampling, cropping) happens later, inside
each backbone's extractor, so nothing model-specific is baked in here.

RAD-ChestCT needs no preparation: its Zenodo distribution is already one .npz
per scan (key "ct", int16, (Z, H, W)), which the loader reads directly.

Idempotent: existing outputs are validated and skipped, so interrupted runs
resume cheaply.

Usage
-----
    python -m ctbench.prepare_ctrate \\
        --split valid \\
        --raw-root  /data/CT-RATE/dataset/train_valid \\
        --metadata  /data/CT-RATE/dataset/metadata/validation_metadata.csv \\
        --out-dir   $CTBENCH_DATA_ROOT/CT-RATE_valid_hu

    # only the volumes the benchmark actually evaluates
    python -m ctbench.prepare_ctrate ... --manifest splits/splits.csv --experiment ctrate_mil
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

DATA_ROOT = os.environ.get("CTBENCH_DATA_ROOT", "./data")


def load_metadata(csv_path):
    """VolumeName -> (slope, intercept). Accepts the train or validation CSV."""
    meta = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("VolumeName") or row.get("volume_name")
            if not name:
                continue
            name = name.replace(".nii.gz", "")
            try:
                meta[name] = (float(row["RescaleSlope"]),
                              float(row["RescaleIntercept"]))
            except (KeyError, ValueError):
                continue
    if not meta:
        raise SystemExit(f"No RescaleSlope/RescaleIntercept rows in {csv_path}")
    return meta


def nifti_path(raw_root, volume_id):
    """CT-RATE layout: {raw_root}/{split}/{split}_{pid}/{split}_{pid}_{scan}/{volume}.nii.gz"""
    parts = volume_id.split("_")
    if len(parts) < 4:
        return None
    split, pid, scan = parts[0], parts[1], parts[2]
    return os.path.join(raw_root, split, f"{split}_{pid}",
                        f"{split}_{pid}_{scan}", f"{volume_id}.nii.gz")


def is_done(path):
    """A cached volume counts as done iff it loads as a 3-D float16 array."""
    if not os.path.exists(path):
        return False
    try:
        a = np.load(path, mmap_mode="r")
        return a.ndim == 3 and a.dtype == np.float16
    except Exception:
        return False


def convert_one(args):
    volume_id, src, dst, slope, intercept = args
    if is_done(dst):
        return volume_id, "skipped", None
    if not os.path.exists(src):
        return volume_id, "missing", src
    try:
        import nibabel as nib
        raw = nib.load(src).get_fdata(dtype=np.float32)      # (H, W, Z)
        hu = raw * slope + intercept
        hu = hu.transpose(2, 0, 1).astype(np.float16)        # (Z, H, W)
        if not np.isfinite(hu).all():
            return volume_id, "nonfinite", None
        tmp = dst + ".tmp.npy"
        np.save(tmp, hu)
        os.replace(tmp, dst)                                  # atomic: no torn files
        return volume_id, "done", None
    except Exception as e:
        return volume_id, "failed", f"{type(e).__name__}: {e}"


def volumes_from_manifest(path, experiment, dataset="ct-rate"):
    """Read volume ids from splits.csv (any role) or a plain one-per-line list."""
    ids = []
    with open(path, newline="") as f:
        head = f.readline()
        f.seek(0)
        if "," in head and "volume_id" in head:
            for row in csv.DictReader(f):
                if row.get("dataset") != dataset:
                    continue
                if experiment and row.get("experiment") != experiment:
                    continue
                ids.append(row["volume_id"])
        else:
            ids = [l.strip() for l in f if l.strip()]
    return sorted(set(ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True,
                    help="CT-RATE dataset/train_valid directory")
    ap.add_argument("--metadata", required=True,
                    help="train_metadata.csv or validation_metadata.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", default=None,
                    help="splits.csv or a plain volume-id list; default converts "
                         "every volume named in the metadata CSV")
    ap.add_argument("--experiment", default=None,
                    help="restrict a splits.csv manifest to one experiment")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    meta = load_metadata(args.metadata)
    ids = (volumes_from_manifest(args.manifest, args.experiment)
           if args.manifest else sorted(meta))
    if args.limit:
        ids = ids[: args.limit]
    os.makedirs(args.out_dir, exist_ok=True)

    jobs, no_meta = [], []
    for vid in ids:
        if vid not in meta:
            no_meta.append(vid)
            continue
        src = nifti_path(args.raw_root, vid)
        if src is None:
            no_meta.append(vid)
            continue
        slope, intercept = meta[vid]
        jobs.append((vid, src, os.path.join(args.out_dir, f"{vid}.npy"),
                     slope, intercept))

    if no_meta:
        print(f"[warn] {len(no_meta)} volumes have no metadata row "
              f"(e.g. {no_meta[:3]}); skipping", flush=True)

    counts = {"done": 0, "skipped": 0, "missing": 0, "failed": 0, "nonfinite": 0}
    problems = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(convert_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            vid, status, detail = fut.result()
            counts[status] += 1
            if status not in ("done", "skipped"):
                problems.append((vid, status, detail))
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} {counts}", flush=True)

    print(f"[prepare_ctrate] {counts} of {len(jobs)}", flush=True)
    for vid, status, detail in problems[:20]:
        print(f"  {status}: {vid} {detail or ''}", flush=True)
    sys.exit(1 if (counts["failed"] or counts["nonfinite"]) else 0)


if __name__ == "__main__":
    main()
