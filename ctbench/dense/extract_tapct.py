#!/usr/bin/env python
"""Per-slice CLS + patch embeddings for TAP-CT-B-2D over the 414 dense scans.

Mirrors the model-comparison 2D dense protocol (body-cropped square ROI,
per-chunk bbox as in ctrate_generate_embeddings_model_comparison.py) but
applies TAP-CT's own normalization contract (clip [-1008,822], z-score) to the
raw-HU crop instead of the DALE stats, since TAP-CT is an external model
evaluated under its native input statistics.

Output: {out_root}/tap_ct_2d/cropped_256/{vol}.npz
    cls   : [D, 768]      float32
    patch : [D, 196, 768] float32   (14x14 grid, register tokens dropped)
"""
import argparse
import os
import sys

import numpy as np
import torch

from ctbench.dense.extract_2d import Cropped256Preprocessor
from ctbench.backbones.loader import (
    BENCHMARK_SPECS, load_benchmark_model, _extract_tapct_slices)

CHUNK = 256          # slices per bbox/crop chunk (published protocol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hu_dir", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--weights", default=None,
                    help="override spec weights dir (DGX path)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vols = [l.strip() for l in open(args.manifest) if l.strip()]
    if args.limit:
        vols = vols[: args.limit]
    out_dir = os.path.join(args.out_root, "tap_ct_2d", "cropped_256")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    override = {"weights": args.weights} if args.weights else None
    model, spec = load_benchmark_model("tap_ct_2d", device=device,
                                       spec_override=override)
    model = model.to(device)
    prep = Cropped256Preprocessor()      # used for geometry only, not stats

    done = skipped = failed = 0
    for i, vol in enumerate(vols):
        out_path = os.path.join(out_dir, f"{vol}.npz")
        if os.path.exists(out_path):
            skipped += 1
            continue
        hu_path = os.path.join(args.hu_dir, f"{vol}.npy")
        if not os.path.exists(hu_path):
            print(f"[MISS] {hu_path}", flush=True); failed += 1; continue
        try:
            hu = np.load(hu_path).astype(np.float32)          # [D,H,W]
            all_cls, all_patch = [], []
            for s0 in range(0, hu.shape[0], CHUNK):
                sl = torch.from_numpy(hu[s0:s0 + CHUNK]).unsqueeze(1)  # [b,1,H,W]
                sl = sl.to(device)
                body = prep.compute_body_mask(sl)
                r0, r1, c0, c1 = prep.get_global_bbox(body)
                crop = prep.crop_square_roi(sl, r0, r1, c0, c1,
                                            spec["input_size"])  # raw HU 224^2
                crop = crop.squeeze(1).cpu()                     # [b,224,224]
                cls, patch = _extract_tapct_slices(model, spec, crop, device)
                all_cls.append(cls)
                all_patch.append(patch)
            np.savez_compressed(out_path,
                                cls=np.concatenate(all_cls, axis=0),
                                patch=np.concatenate(all_patch, axis=0))
            done += 1
        except Exception as e:
            print(f"[FAIL] {vol}: {type(e).__name__}: {e}", flush=True)
            failed += 1
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(vols)} done={done} skip={skipped} fail={failed}",
                  flush=True)

    print(f"[tap_ct_2d] done={done} skipped={skipped} failed={failed} "
          f"of {len(vols)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
