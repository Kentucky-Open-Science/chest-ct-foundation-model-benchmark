#!/usr/bin/env python
"""Grid-14 dense ground truth for TAP-CT-B-2D (patch 16 @ 224 -> 14x14).

Thin wrapper over extract_model_comparison_groundtruth's extractors with
patch_grid_sizes={"tap_ct_2d": 14}, writing to a fresh GT root so the existing
model-comparison GT stays untouched. Copies patient_splits.json across so the
probe script can resolve the split.
"""
import argparse
import os
import shutil

from ctbench.dense.groundtruth_2d import (
    _get_rex_validation_volumes,
    extract_rex_groundtruth,
    extract_totalseg_groundtruth,
)

GRIDS = {"tap_ct_2d": 14}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rex_json", required=True)
    ap.add_argument("--rex_masks_dir", required=True)
    ap.add_argument("--ct_volumes_dir", required=True)
    ap.add_argument("--totalseg_dir", required=True)
    ap.add_argument("--src_gt_root", required=True,
                    help="existing model_comparison_groundtruth (for the split json)")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for f in ("patient_splits.json", "volume_names.json"):
        src = os.path.join(args.src_gt_root, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.output_dir, f))

    volume_names = _get_rex_validation_volumes(args.rex_json)
    print(f"{len(volume_names)} volumes")

    extract_rex_groundtruth(
        rex_json_path=args.rex_json,
        masks_dir=args.rex_masks_dir,
        ct_volumes_dir=args.ct_volumes_dir,
        volume_names=volume_names,
        output_dir=args.output_dir,
        patch_grid_sizes=GRIDS,
    )
    extract_totalseg_groundtruth(
        totalseg_dir=args.totalseg_dir,
        volume_names=volume_names,
        output_dir=args.output_dir,
        patch_grid_sizes=GRIDS,
    )


if __name__ == "__main__":
    main()
