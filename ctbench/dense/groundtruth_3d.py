#!/usr/bin/env python
"""Dense ground truth for volumetric (3D) benchmark backbones.

Builds token-level TotalSegmentator / ReXGroundingCT labels matching the token
geometry of each 3D model, in the [1, C, N] layout run_model_comparison_probes
consumes for patch probes (its ndim==3 branch: [D,C,N] -> [D*N, C]).

Grids covered:
  grid24  : colipri and ct_clip both map the full volume onto a 24^3 token
            grid (192^3/8^3 and (240,480,480)/(10,20,20) respectively), so one
            label grid serves both. Cell boundaries use the same integer
            partition as the 2D pipeline (int(i*dim/24) .. int((i+1)*dim/24)).
  ct_fm   : one token per MONAI sliding window; window origins are read from
            the extraction npz (saved by dense3d_extract.py), mapped back to
            original coordinates via the saved foreground-crop offset.

Label conventions mirror extract_model_comparison_groundtruth.py exactly:
  TS  : fractional organ coverage among FOREGROUND voxels of the cell
        (organ ids 1..118 -> channels 0..117), float16.
  ReX : any positive voxel in the cell, uint8, channels via the JSON
        finding->class map.

Output:
  {out_root}/totalseg/{vol}.nii.gz.npz : patch_labels_colipri, patch_labels_ct_clip
                                         (same grid24 array), patch_labels_ct_fm
  {out_root}/rex/{vol}.nii.gz.npz      : same keys, 14 channels
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
from tqdm import tqdm

from ctbench.dense.groundtruth_2d import (
    _build_finding_to_class_map,
    _get_finding_to_class_for_scan,
)

NUM_TS = 118
NUM_REX = 14
GRID = 24


def _cell_index(dim, grid=GRID):
    """Voxel -> cell id along one axis, matching int(i*dim/grid) boundaries."""
    return (np.arange(dim, dtype=np.int64) * grid) // dim


def ts_grid24(seg):
    """seg [D,H,W] int organ ids -> [GRID^3, 118] float16 fractional coverage."""
    D, H, W = seg.shape
    ci = (_cell_index(D)[:, None, None] * GRID * GRID
          + _cell_index(H)[None, :, None] * GRID
          + _cell_index(W)[None, None, :])            # [D,H,W] cell ids
    flat_cell = ci.ravel()
    flat_seg = seg.ravel()
    fg = flat_seg > 0
    n_cells = GRID ** 3
    out = np.zeros((n_cells, NUM_TS), dtype=np.float32)
    fg_count = np.bincount(flat_cell[fg], minlength=n_cells).astype(np.float32)
    valid = (flat_seg >= 1) & (flat_seg <= NUM_TS)
    pair = flat_cell[valid] * NUM_TS + (flat_seg[valid] - 1)
    counts = np.bincount(pair, minlength=n_cells * NUM_TS).astype(np.float32)
    counts = counts.reshape(n_cells, NUM_TS)
    nz = fg_count > 0
    out[nz] = counts[nz] / fg_count[nz, None]
    return out.astype(np.float16)


def rex_grid24(mask14):
    """mask14 [D,14,H,W] bool -> [GRID^3, 14] uint8 (any voxel positive)."""
    D, _, H, W = mask14.shape
    cd, ch, cw = _cell_index(D), _cell_index(H), _cell_index(W)
    out = np.zeros((GRID ** 3, NUM_REX), dtype=np.uint8)
    for c in range(NUM_REX):
        m = mask14[:, c]
        if not m.any():
            continue
        ds, hs, ws = np.nonzero(m)
        cells = cd[ds] * GRID * GRID + ch[hs] * GRID + cw[ws]
        out[np.unique(cells), c] = 1
    return out


def window_labels(seg, mask14, locations, patch_size, crop_min):
    """Per-sliding-window labels in ORIGINAL volume coordinates.

    locations are window starts in cropped coords; crop_min maps them back.
    Windows may be partially out of the original bounds after padding: clip.
    """
    Dv, Hv, Wv = seg.shape
    pd, ph, pw = (int(v) for v in patch_size)
    n = len(locations)
    ts = np.zeros((n, NUM_TS), dtype=np.float32)
    rex = np.zeros((n, NUM_REX), dtype=np.uint8)
    for i, (d0, h0, w0) in enumerate(locations):
        d0 += int(crop_min[0]); h0 += int(crop_min[1]); w0 += int(crop_min[2])
        d1, h1, w1 = min(d0 + pd, Dv), min(h0 + ph, Hv), min(w0 + pw, Wv)
        d0, h0, w0 = max(d0, 0), max(h0, 0), max(w0, 0)
        if d1 <= d0 or h1 <= h0 or w1 <= w0:
            continue
        cell = seg[d0:d1, h0:h1, w0:w1]
        fgv = cell[cell > 0]
        if fgv.size:
            ids, cnt = np.unique(fgv, return_counts=True)
            ok = (ids >= 1) & (ids <= NUM_TS)
            ts[i, ids[ok] - 1] = cnt[ok] / fgv.size
        sub = mask14[d0:d1, :, h0:h1, w0:w1]
        rex[i] = sub.any(axis=(0, 2, 3)).astype(np.uint8)
    return ts.astype(np.float16), rex


def load_ts_mask(ts_dir, vol_name):
    base = vol_name.replace(".nii.gz", "")
    parts = base.split("_")
    sp, pid, sid, rid = parts[0], parts[1], parts[2], parts[3]
    seg_path = os.path.join(ts_dir, f"{sp}_{pid}", f"{sp}_{pid}_{sid}",
                            f"{sp}_{pid}_{sid}_{rid}.nii.gz")
    if not os.path.exists(seg_path):
        return None
    img = nib.load(seg_path)
    seg = np.asarray(img.dataobj, dtype=np.int32)
    if seg.ndim == 4:
        seg = seg[..., 0]
    return np.transpose(seg, (2, 0, 1))               # [D,H,W]


def load_rex_mask(masks_dir, vol_name, finding_to_class):
    mask_path = os.path.join(masks_dir, vol_name)
    if not os.path.exists(mask_path):
        return None
    img = nib.load(mask_path)
    m = img.get_fdata(dtype=np.float32)               # [F,H,W,D]
    if m.ndim != 4:
        return None
    F, H, W, D = m.shape
    m = np.transpose(m, (3, 0, 1, 2))                 # [D,F,H,W]
    out = np.zeros((D, NUM_REX, H, W), dtype=bool)
    for f_idx in range(F):
        c = finding_to_class.get(f_idx)
        if c is not None:
            out[:, c] = np.logical_or(out[:, c], m[:, f_idx] > 0.5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ts_dir", required=True)
    ap.add_argument("--rex_json", required=True)
    ap.add_argument("--rex_masks_dir", required=True)
    ap.add_argument("--emb_root", required=True,
                    help="dense3d_extract output root (for ct_fm locations)")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vols = [l.strip() for l in open(args.manifest) if l.strip()]
    if args.limit:
        vols = vols[: args.limit]
    for sub in ("totalseg", "rex"):
        os.makedirs(os.path.join(args.out_root, sub), exist_ok=True)

    cat_to_idx = _build_finding_to_class_map(args.rex_json)
    with open(args.rex_json) as f:
        meta = json.load(f)
    entries = {}
    for key in meta:
        for e in meta[key]:
            entries[e["name"]] = e

    done = failed = 0
    for vol in tqdm(vols):
        vol_nii = vol + ".nii.gz"
        ts_out = os.path.join(args.out_root, "totalseg", f"{vol_nii}.npz")
        rex_out = os.path.join(args.out_root, "rex", f"{vol_nii}.npz")
        if os.path.exists(ts_out) and os.path.exists(rex_out):
            done += 1
            continue
        try:
            seg = load_ts_mask(args.ts_dir, vol_nii)
            if seg is None:
                print(f"[MISS ts] {vol}", flush=True); failed += 1; continue
            entry = entries.get(vol_nii)
            if entry is None:
                print(f"[MISS rex-entry] {vol}", flush=True); failed += 1; continue
            f2c = _get_finding_to_class_for_scan(entry, cat_to_idx)
            mask14 = load_rex_mask(args.rex_masks_dir, vol_nii, f2c)
            if mask14 is None:
                print(f"[MISS rex-mask] {vol}", flush=True); failed += 1; continue
            if mask14.shape[0] != seg.shape[0]:
                print(f"[DIM] {vol}: rex D={mask14.shape[0]} ts D={seg.shape[0]}",
                      flush=True)
                failed += 1
                continue

            ts24 = ts_grid24(seg)                      # [13824, 118]
            rex24 = rex_grid24(mask14)                 # [13824, 14]

            ctfm_npz = os.path.join(args.emb_root, "ct_fm", "native", f"{vol}.npz")
            if not os.path.exists(ctfm_npz):
                print(f"[MISS ctfm-emb] {vol}", flush=True); failed += 1; continue
            z = np.load(ctfm_npz)
            orig = tuple(int(v) for v in z["orig_shape"])
            if orig != tuple(seg.shape):
                print(f"[DIM] {vol}: HU {orig} != ts mask {tuple(seg.shape)} -- "
                      f"masks are not voxel-aligned with the HU volume",
                      flush=True)
                failed += 1
                continue
            ts_fm, rex_fm = window_labels(seg, mask14, z["locations"],
                                          z["patch_size"], z["crop_min"])
            n_tok = z["patch"].shape[1]
            if ts_fm.shape[0] != n_tok:
                print(f"[DIM] {vol}: ctfm gt {ts_fm.shape[0]} != emb {n_tok}",
                      flush=True)
                failed += 1
                continue

            # [1, C, N] layout for the probe loader's ndim==3 branch
            np.savez_compressed(
                ts_out,
                patch_labels_colipri=ts24.T[None].astype(np.float16),
                patch_labels_ct_clip=ts24.T[None].astype(np.float16),
                patch_labels_ct_fm=ts_fm.T[None].astype(np.float16))
            np.savez_compressed(
                rex_out,
                patch_labels_colipri=rex24.T[None],
                patch_labels_ct_clip=rex24.T[None],
                patch_labels_ct_fm=rex_fm.T[None])
            done += 1
        except Exception as e:
            print(f"[FAIL] {vol}: {type(e).__name__}: {e}", flush=True)
            failed += 1

    print(f"dense3d_gt: done={done} failed={failed} of {len(vols)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
