#!/usr/bin/env python
"""Build the label CSVs the probes read, from the official dataset downloads.

The benchmark distributes no labels. This script derives them:

CT-RATE (multi-abnormality labels)
    The probes read CT-RATE's own predicted-label CSVs unchanged. Point
    --ctrate-labels-dir at the `multi_abnormality_labels` directory of your
    CT-RATE download and the two files are copied into place:
        train_predicted_labels.csv  ->  <out-dir>/train_predicted_labels.csv
        valid_predicted_labels.csv  ->  <out-dir>/valid_predicted_labels.csv

RAD-ChestCT (16-class mapped labels)
    The external-transfer arms use RAD-ChestCT's abnormality labels mapped to
    the 16 classes shared with CT-RATE. Point --rad-labels-dir at the directory
    holding the official label CSVs from the Zenodo release
    (imgtrain/imgvalid/imgtest_Abnormality_and_Location_Labels.csv) and the
    mapped file is written to <out-dir>/RAD-ChestCT/rad_labels.csv.

    Each mapped class is the union (max) of one or more RAD-ChestCT
    abnormalities over ALL location columns (`<abnormality>*<location>`).
    The mapping below reproduces the file used for the paper exactly
    (verified column-for-column over all 3,630 volumes).

Usage:
    python -m ctbench.prepare_labels \
        --ctrate-labels-dir $CTBENCH_DATA_ROOT/CT-RATE/dataset/multi_abnormality_labels \
        --rad-labels-dir    $CTBENCH_DATA_ROOT/RAD-ChestCT \
        --out-dir           $CTBENCH_DATA_ROOT
"""

import argparse
import csv
import os
import shutil

# 16 output classes -> RAD-ChestCT abnormality prefixes whose union (over all
# location columns) defines the class. Order matches configs/error_bars.yaml
# `rad_chestct_classes`.
RAD_CLASS_MAP = {
    "Calcification": ["calcification"],
    "Cardiomegaly": ["cardiomegaly"],
    "Pericardial effusion": ["pericardial_effusion"],
    "Hiatal hernia": ["hernia"],
    "Emphysema": ["emphysema"],
    "Atelectasis": ["atelectasis"],
    "Lung nodule": ["nodule"],
    "Lung opacity": ["opacity"],
    "Pulmonary fibrotic sequela": ["fibrosis"],
    "Pleural effusion": ["pleural_effusion"],
    "Peribronchial thickening": ["bronchial_wall_thickening"],
    "Consolidation": ["consolidation"],
    "Bronchiectasis": ["bronchiectasis"],
    "Interlobular septal thickening": ["septal_thickening"],
    "Lymphadenopathy": ["lymphadenopathy"],
    "Medical material": [
        "catheter_or_port", "chest_tube", "clip", "gi_tube",
        "hardware", "pacemaker_or_defib", "stent", "tracheal_tube",
    ],
}

RAD_SOURCE_FILES = [
    "imgtrain_Abnormality_and_Location_Labels.csv",
    "imgvalid_Abnormality_and_Location_Labels.csv",
    "imgtest_Abnormality_and_Location_Labels.csv",
]

CTRATE_LABEL_FILES = ["train_predicted_labels.csv", "valid_predicted_labels.csv"]


def build_rad_labels(rad_dir, out_path):
    rows_out = []
    for fn in RAD_SOURCE_FILES:
        path = os.path.join(rad_dir, fn)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found -- expected the official RAD-ChestCT label "
                f"CSVs ({', '.join(RAD_SOURCE_FILES)}) in --rad-labels-dir"
            )
        with open(path) as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
            id_col = cols[0]  # NoteAcc_DEID
            # abnormality prefix -> its location columns, resolved per file
            prefix_cols = {}
            for prefixes in RAD_CLASS_MAP.values():
                for p in prefixes:
                    if p not in prefix_cols:
                        prefix_cols[p] = [
                            c for c in cols if c.split("*")[0] == p
                        ]
                        if not prefix_cols[p]:
                            raise KeyError(
                                f"No '{p}*<location>' columns in {fn}"
                            )
            for row in reader:
                out = {"NoteAcc_DEID": row[id_col]}
                for cls, prefixes in RAD_CLASS_MAP.items():
                    val = 0.0
                    for p in prefixes:
                        for c in prefix_cols[p]:
                            if float(row[c]) > 0:
                                val = 1.0
                                break
                        if val:
                            break
                    out[cls] = val
                rows_out.append(out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["NoteAcc_DEID"] + list(RAD_CLASS_MAP.keys())
        )
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {len(rows_out)} rows -> {out_path}")


def copy_ctrate_labels(labels_dir, out_dir):
    for fn in CTRATE_LABEL_FILES:
        src = os.path.join(labels_dir, fn)
        if not os.path.exists(src):
            raise FileNotFoundError(
                f"{src} not found -- expected CT-RATE's multi_abnormality_labels "
                f"directory (holding {', '.join(CTRATE_LABEL_FILES)})"
            )
        dst = os.path.join(out_dir, fn)
        shutil.copyfile(src, dst)
        print(f"Copied {src} -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ctrate-labels-dir", default=None,
                    help="CT-RATE multi_abnormality_labels directory")
    ap.add_argument("--rad-labels-dir", default=None,
                    help="Directory with the official RAD-ChestCT label CSVs")
    ap.add_argument("--out-dir",
                    default=os.environ.get("CTBENCH_DATA_ROOT", "./data"),
                    help="Where the probe-facing CSVs are written "
                         "(default: $CTBENCH_DATA_ROOT)")
    args = ap.parse_args()
    if not args.ctrate_labels_dir and not args.rad_labels_dir:
        ap.error("nothing to do: pass --ctrate-labels-dir and/or --rad-labels-dir")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.ctrate_labels_dir:
        copy_ctrate_labels(args.ctrate_labels_dir, args.out_dir)
    if args.rad_labels_dir:
        build_rad_labels(
            args.rad_labels_dir,
            os.path.join(args.out_dir, "RAD-ChestCT", "rad_labels.csv"),
        )


if __name__ == "__main__":
    main()
