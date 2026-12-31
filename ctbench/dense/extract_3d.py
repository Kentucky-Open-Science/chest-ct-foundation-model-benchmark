#!/usr/bin/env python
"""Extract token-grid embeddings from 3D benchmark backbones for dense probing.

For each volume in the manifest, runs the frozen backbone and saves the token
sequence in the shape the model-comparison probe script expects:

    {out_root}/{model_key}/native/{vol}.npz
        patch : [1, N_tokens, C_emb] float32
        (ct_fm only) locations   : [N, 3] int32  window start (cropped coords)
                     patch_size  : [3]  int32
                     crop_min    : [3]  int32  foreground-crop offset (orig coords)
                     cropped_shape, orig_shape : [3] int32

Token order matches utils.benchmark_backbone_loader._flatten_tokens: row-major
over the model's (D',H',W') grid. colipri and ct_clip both emit a 24^3 grid over
the full resized volume; ct_fm emits one token per MONAI sliding window.

Run inside the per-model benchmark container with PYTHONPATH=/app (same layout
and config as generate_benchmark_embeddings.py).
"""
import argparse
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from ctbench.backbones.loader import (
    load_benchmark_model,
    extract_volume_features,
    _as_tensor,
    _foreground_crop,
)


def _foreground_box(vol_t):
    """Replicate _foreground_crop's box (x > 0 on raw HU) and return the offset."""
    mask = vol_t > 0.0
    if not mask.any():
        return (0, 0, 0)
    ds, hs, ws = torch.where(mask)
    return (int(ds.min()), int(hs.min()), int(ws.min()))


def extract_ctfm_with_locations(model, spec, volume_hu, device):
    """_extract_ctfm, plus the window locations the tokens correspond to."""
    from monai.inferers import SlidingWindowSplitter

    vol = _as_tensor(volume_hu)
    crop_min = _foreground_box(vol)
    vol = _foreground_crop(vol, 0.0)
    cropped_shape = tuple(vol.shape)
    lo, hi = spec["hu_clip"]
    vol = torch.clamp(vol, lo, hi)
    vol = (vol - lo) / (hi - lo)
    x = vol.unsqueeze(0).unsqueeze(0)

    splitter = SlidingWindowSplitter(spec["patch_size"], spec["overlap"])

    def _to_5d(p):
        while p.ndim < 5:
            p = p.unsqueeze(0)
        while p.ndim > 5:
            p = p.squeeze(0)
        return p

    patches, locations = [], []
    for item in splitter(x):
        if isinstance(item, (tuple, list)):
            p, loc = item[0], item[1]
        else:
            p, loc = item, None
        patches.append(_to_5d(p))
        locations.append(tuple(int(v) for v in loc) if loc is not None else None)

    feats = []
    bs = spec["batch_size"]
    with torch.no_grad():
        for i in range(0, len(patches), bs):
            batch = torch.cat(patches[i:i + bs], dim=0).to(device)
            out = model(batch)
            feats.append(out.float().cpu())
    feats = torch.cat(feats, dim=0)

    cap = spec.get("max_tokens")
    if cap and feats.shape[0] > cap:
        feats = feats[:cap]
        locations = locations[:cap]

    if any(l is None for l in locations):
        raise RuntimeError("SlidingWindowSplitter did not yield locations; "
                           "cannot build dense ground truth for ct_fm")
    return (feats.numpy().astype(np.float32), np.asarray(locations, np.int32),
            np.asarray(spec["patch_size"], np.int32),
            np.asarray(crop_min, np.int32),
            np.asarray(cropped_shape, np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_key", required=True,
                    choices=["colipri", "ct_clip", "ct_fm"])
    ap.add_argument("--config", required=True,
                    help="benchmark_embeddings yaml (for per-model weight paths)")
    ap.add_argument("--manifest", required=True,
                    help="volume ids: a text file of bare ids (e.g. "
                         "valid_1001_a_1), or the dense ground truth's "
                         "volume_names.json")
    ap.add_argument("--hu_dir", required=True,
                    help="directory of {vol}.npy raw-HU volumes")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.manifest.endswith(".json"):
        import json
        vols = [os.path.splitext(v)[0] for v in json.load(open(args.manifest))]
    else:
        vols = [l.strip() for l in open(args.manifest) if l.strip()]
    if args.limit:
        vols = vols[: args.limit]
    out_dir = os.path.join(args.out_root, args.model_key, "native")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = OmegaConf.load(args.config)
    spec_override = OmegaConf.to_container(config.models[args.model_key],
                                           resolve=True)
    # The historical dense targets use the full resized grid, before the
    # orientation, spacing and crop changes in the volume-level comparison.
    spec_override["native_preproc"] = False
    model, spec = load_benchmark_model(args.model_key, device=device,
                                       spec_override=spec_override)

    done = skipped = failed = 0
    for i, vol_name in enumerate(vols):
        out_path = os.path.join(out_dir, f"{vol_name}.npz")
        if os.path.exists(out_path):
            skipped += 1
            continue
        hu_path = os.path.join(args.hu_dir, f"{vol_name}.npy")
        if not os.path.exists(hu_path):
            print(f"[MISS] no HU volume: {hu_path}", flush=True)
            failed += 1
            continue
        try:
            volume_hu = np.load(hu_path)
            if args.model_key == "ct_fm":
                feats, locs, psize, cmin, cshape = extract_ctfm_with_locations(
                    model, spec, volume_hu, device)
                np.savez_compressed(
                    out_path, patch=feats[None],  # [1, N, C]
                    locations=locs, patch_size=psize, crop_min=cmin,
                    cropped_shape=cshape,
                    orig_shape=np.asarray(volume_hu.shape, np.int32))
            else:
                feats = extract_volume_features(model, spec, volume_hu, device)
                np.savez_compressed(out_path, patch=feats[None])  # [1, N, C]
            done += 1
        except Exception as e:  # keep the sweep alive; report at the end
            print(f"[FAIL] {vol_name}: {type(e).__name__}: {e}", flush=True)
            failed += 1
        if (i + 1) % 25 == 0:
            print(f"  progress {i+1}/{len(vols)} (done={done} skip={skipped} "
                  f"fail={failed})", flush=True)

    print(f"[{args.model_key}] done={done} skipped={skipped} failed={failed} "
          f"of {len(vols)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
