"""
Benchmark CT Foundation Model Backbone Loader.

Loads frozen benchmark backbones and extracts per-volume token-sequence
embeddings that drop straight into the error_bars MIL probe pipeline
(ctbench/data/embeddings.py reads .npz key "embeddings" of shape
(seq, D)):

  - rad_dino : 2D HF Dinov2Model          per-slice CLS  -> (n_slices, 768)
  - dinov3   : 2D HF DINOv3ViTModel       per-slice CLS  -> (n_slices, 1024)
  - colipri  : 3D Primus-M (colipri)      raw 3D patches -> (13824, 864)
  - ct_clip  : 3D CTViT (transformer_maskgit) tokens   -> (13824, 512)
  - merlin   : 3D i3_resnet (merlin-vlm)  pooled embed  -> (1, 2048)
  - ct_fm    : 3D SegResEncoder (MONAI)   1 token/patch -> (N_patches, 512)
  - levljepa_ct_raw    : 3D Primus-M (our LeVLJEPA-CT)  raw 3D patches -> (13824, 864)
  - levljepa_ct_pooled : 3D Primus-M (our LeVLJEPA-CT)  pooled embed  -> (1, 768)

Each model is loaded once (frozen, .eval()) and cached for reuse across
volumes. For the four 3D volume classifiers, the benchmark config sets
native_preproc and supplies the stored axis directions and voxel spacing.
The original dense localization protocol still uses its full-volume grid
so that tokens align with the corresponding ground truth.

Usage:
    from ctbench.backbones.loader import load_benchmark_model, extract_volume_features
    model, spec = load_benchmark_model("rad_dino", device)
    feats = extract_volume_features(model, spec, volume_hu, device)  # (seq, D) float32
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

# --- Configurable roots ---
# Every on-disk location is read from the environment so no deployment path is
# baked into the package. Override per site, or override individual `weights`
# entries via the config (configs/benchmark_embeddings.yaml).
#
#   CTBENCH_MODEL_ROOT      -- downloaded public benchmark backbones, in the
#                              layout below (rad-dino/, colipri/, CT-FM/, ...)
#   CTBENCH_CHECKPOINT_ROOT -- externally trained checkpoints (.ckpt) read in
#                              place rather than copied into the model root
CTBENCH_MODEL_ROOT = os.environ.get("CTBENCH_MODEL_ROOT", "./benchmark_models")
CTBENCH_CHECKPOINT_ROOT = os.environ.get("CTBENCH_CHECKPOINT_ROOT", "./checkpoints")

# --- Model specifications ---
# `weights` are defaults built from the roots above; override per model via the
# config (configs/benchmark_embeddings.yaml).
BENCHMARK_SPECS = {
    # --- 2D DALE-CT family + Finetuned DINOv2 (family 2d_cls) -------------
    # Per-slice CLS bags with the cropped_256 body-crop preprocessing the
    # paper's MIL probes use. Loading and per-model HU normalization are
    # delegated to ctbench.backbones.hf_loader (weights on the HF Hub; set
    # "weights_path" in the config override to read a local checkpoint).
    "dale_ct_u": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-U",
    },
    "dale_ct_g1": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-G1",
    },
    "dale_ct_g2": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-G2",
    },
    "dale_ct_d1": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-D1",
    },
    "dale_ct_d2": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-D2",
    },
    "dale_ct_0": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-0",
    },
    "dale_ct_1s_v2": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-1S-v2",
    },
    "dale_ct_2s": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-2S",
    },
    "dale_ct_0_l": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "DALE-CT-0-L",
    },
    "dinov2_finetuned": {
        "family": "2d_cls",
        "embed_dim": 1024,
        "display_name": "Finetuned DINOv2",
    },
    "rad_dino": {
        "family": "2d_hf",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "rad-dino"),          # HF dir (model.safetensors)
        "embed_dim": 768,
        "hu_window": [-1500.0, 600.0],                    # lung window -> [0,255] uint8
        "processor_use_fast": False,                      # BitImageProcessor (matches rad_dino src)
        "display_name": "RAD-DINO",
    },
    "dinov3": {
        "family": "2d_hf",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "dinov3-vitl16-pretrain-lvd1689m"),
        "embed_dim": 1024,
        "hu_window": [-1500.0, 600.0],
        "processor_use_fast": True,                       # DINOv3ViTImageProcessorFast
        "display_name": "DINOv3",
    },
    "colipri": {
        "family": "3d_colipri",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "colipri/model.safetensors"),
        "embed_dim": 864,                                 # raw backbone (projector->768 unused)
        "input_size": 192,                                # 192^3, patch 8^3 -> 24^3 = 13824 tokens
        "hu_clip": [-1000.0, 1000.0],
        "display_name": "COLIPRI",
    },
    "levljepa_ct_raw": {
        "family": "3d_levljepa_ct",
        # Our trained LeVLJEPA-CT (Primus-M arch == COLIPRI); weights overridden by
        # the config to a Lightning .ckpt. Raw backbone tokens, matching
        # COLIPRI's input_dim 864 (projector->768 + pooler unused on this path).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "levljepa_ct/24987_last.ckpt"),
        "embed_dim": 864,
        "input_size": 192,                                # 192^3, patch 8^3 -> 24^3 = 13824 tokens
        "hu_clip": [-1000.0, 1000.0],
        "pool": False,                                    # project=False, pool=False -> raw backbone
        "display_name": "LeVLJEPA-CT (raw)",
    },
    "levljepa_ct_pooled": {
        "family": "3d_levljepa_ct",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "levljepa_ct/24987_last.ckpt"),
        "embed_dim": 768,                                 # trained pooled image_raw (project+pool)
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": True,                                     # project=True, pool=True -> (1, 768)
        "display_name": "LeVLJEPA-CT (pooled)",
    },
    "levljepa_ct_raw_lr1e5": {
        "family": "3d_levljepa_ct",
        # 25117 = LeVLJEPA-CT WSD lr_backbone=1e-5 (the 'cosine' run that was actually
        # WSD on the :lazy6 image — lr_schedule=cosine was a no-op). Same arch/extract as
        # 24987; weights overridden by the config to 25117_last.ckpt. Own output
        # dirs (no 24987 overwrite).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "levljepa_ct/25117_last.ckpt"),
        "embed_dim": 864,
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": False,
        "display_name": "LeVLJEPA-CT 1e-5 (raw)",
    },
    "levljepa_ct_pooled_lr1e5": {
        "family": "3d_levljepa_ct",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "levljepa_ct/25117_last.ckpt"),
        "embed_dim": 768,
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": True,
        "display_name": "LeVLJEPA-CT 1e-5 (pooled)",
    },
    # --- multimodal-ct master-log arms (region-vs-global experiment) -------------------
    # Same Primus-M architecture and extraction path as the 24987/25117 entries above;
    # only the checkpoint differs. `raw` (pool=False) is the readout that won the earlier
    # benchmark, so it is the one registered for each arm. Checkpoints live in the
    # multimodal-ct repo, so `weights` resolves under CTBENCH_CHECKPOINT_ROOT
    # rather than CTBENCH_MODEL_ROOT -- no copy to keep in sync with a live run.
    #
    # The pair that carries the experiment: g3_fix_lr1e4 is the GLOBAL baseline and
    # r1_region_k1 is the REGION arm at MATCHED SIGReg N, so the difference between those
    # two is pairing granularity alone. r1_region_full is the method uncapped.
    "levljepa_ct_g3_global": {
        "family": "3d_levljepa_ct",
        "weights": os.path.join(CTBENCH_CHECKPOINT_ROOT,
                            "multimodal-ct/runs/g3/g3_fix_lr1e4_global_ep1/ckpt/last.ckpt"),
        "embed_dim": 864,
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": False,
        "display_name": "LeVLJEPA-CT global (g3 lr1e-4)",
    },
    "levljepa_ct_r1_region_k1": {
        "family": "3d_levljepa_ct",
        "weights": os.path.join(CTBENCH_CHECKPOINT_ROOT,
                            "multimodal-ct/runs/r1/r1_region_k1_region_ep1/ckpt/last.ckpt"),
        "embed_dim": 864,
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": False,
        "display_name": "LeVLJEPA-CT region k=1 (matched N)",
    },
    "levljepa_ct_r1_region_full": {
        "family": "3d_levljepa_ct",
        "weights": os.path.join(CTBENCH_CHECKPOINT_ROOT,
                            "multimodal-ct/runs/r1/r1_region_full_region_ep1/ckpt/last.ckpt"),
        "embed_dim": 864,
        "input_size": 192,
        "hu_clip": [-1000.0, 1000.0],
        "pool": False,
        "display_name": "LeVLJEPA-CT region uncapped",
    },
    "ct_clip": {
        "family": "3d_ctclip",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "CT-CHAT/CT-CLIP_v2.pt"),
        "embed_dim": 512,
        "input_shape": (240, 480, 480),                   # (D, H, W); patch 10x20x20 -> 24^3
        "hu_clip": [-1000.0, 1000.0],
        "pad_value": -1.0,
        "display_name": "CT-CLIP",
    },
    "merlin": {
        "family": "3d_merlin",
        # Loaded manually from this .pt by _load_merlin (no auto-download; offline).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "Merlin/i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"),
        "embed_dim": 2048,                                # pooled i3_resnet layer4 (matches CT-FM paper Merlin LP)
        "input_shape": (224, 224, 160),                   # (D,H,W) post-permute; 160 = slice/z = i3_resnet temporal dim
        "hu_clip": [-1000.0, 1000.0],
        "display_name": "Merlin",
    },
    "ct_fm": {
        "family": "3d_ctfm",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "CT-FM/huggingface/pretrained_segresnet.torch"),
        "embed_dim": 512,
        "patch_size": (24, 128, 128),
        "overlap": 0.625,
        "batch_size": 32,
        "hu_clip": [-1024.0, 2048.0],
        "max_tokens": 4096,                               # historical resize path only
        "display_name": "CT-FM",
    },
    "tap_ct_2_5d": {
        "family": "2d_tapct",                             # shares the loader; chunked extractor
        "variant": "2.5d",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "tap_ct_b_2_5d"),
        "embed_dim": 768,
        "input_size": 224,
        "chunk_z": 6,                                     # img_size (6,224,224)
        "patch_z": 1,                                     # patch (1,16,16) -> 1 token row per slice
        "grid": 14,                                       # 224/16
        "num_register_tokens": 4,
        "hu_clip": [-1008.0, 822.0],
        "norm_mean": -86.80862426757812,
        "norm_std": 322.63470458984375,
        "display_name": "TAP-CT-B (2.5D)",
    },
    "tap_ct_3d": {
        "family": "2d_tapct",
        "variant": "3d",
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "tap_ct_b_3d"),
        "embed_dim": 768,
        "input_size": 224,
        "chunk_z": 12,                                    # img_size (12,224,224)
        "patch_z": 4,                                     # patch (4,8,8) -> 3 x 28 x 28 tokens
        "grid": 28,                                       # 224/8
        "num_register_tokens": 4,
        "hu_clip": [-1008.0, 822.0],
        "norm_mean": -86.80862426757812,
        "norm_std": 322.63470458984375,
        "display_name": "TAP-CT-B (3D)",
    },
    "tap_ct_2d": {
        "family": "2d_tapct",
        # TAP-CT ViT-B/16 2D (fomofo/tap-ct-b-2d, arXiv:2512.00872); local
        # snapshot dir (huggingface-cli download fomofo/tap-ct-b-2d).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "tap_ct_b_2d"),
        "embed_dim": 768,
        "input_size": 224,                                # 224^2, patch 16 -> 14x14 grid
        "num_register_tokens": 4,                         # tokens = [CLS, reg*4, 196 patches]
        "hu_clip": [-1008.0, 822.0],                      # model-card contract
        "norm_mean": -86.80862426757812,
        "norm_std": 322.63470458984375,
        "display_name": "TAP-CT-B (2D)",
    },
    "curia_2": {
        "family": "2d_curia",
        # Raidium Curia-2 (raidium/curia-2, gated research license): vanilla
        # transformers Dinov2Model, 1-channel 512^2, patch 16 -> 32x32 grid.
        # Preprocessing per its CuriaImageProcessor: clamp_min at -1000 HU,
        # resize to 512, per-image z-score. No registers; CLS at index 0.
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "curia_2"),
        "embed_dim": 768,
        "input_size": 512,
        "grid": 32,
        "hu_clip_min": -1000.0,
        "display_name": "Curia-2",
    },
    "curia_1": {
        "family": "2d_curia",
        # Raidium Curia v1 (raidium/curia, gated research license): same
        # architecture and contract as curia_2 except its processor config has
        # clip_below_air=false, so no HU clamp -- resize then per-image z-score
        # only (the z-score makes any affine rescale of HU irrelevant).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "curia_1"),
        "embed_dim": 768,
        "input_size": 512,
        "grid": 32,
        "hu_clip_min": None,
        "display_name": "Curia",
    },
    "tangerine": {
        "family": "3d_mae",
        # Tangerine (McConnell et al., UCL; 3D-MAE-MedImaging): ViT-L/16 3D MAE
        # encoder pretrained on 98,588 chest CTs (47% of them the CT-RATE train
        # split -- in-domain on CT-RATE, external on RAD-ChestCT). Contract per
        # the authors' Custom3DDataset/resample_ct_volume: BSpline resample of
        # the full volume to 256^3 (physical extent preserved), clip HU to
        # [-1200, 800], min-max scale to [0, 1]. Patch 16^3 -> 16^3 = 4096
        # tokens + CLS, embed 1024. Weights: Zenodo record 18835750
        # (tangerine.pth); code_dir holds the authors' models_vit.py,
        # patch_three_d.py and util/pos_embed.py (timm >= 0.9).
        "weights": os.path.join(CTBENCH_MODEL_ROOT, "tangerine", "tangerine.pth"),
        "code_dir": os.path.join(CTBENCH_MODEL_ROOT, "tangerine", "code"),
        "embed_dim": 1024,
        "input_size": 256,
        "grid": 16,
        "hu_clip": [-1200.0, 800.0],
        "display_name": "Tangerine",
    },
}

ALL_BENCHMARK_KEYS = ["rad_dino", "dinov3", "tap_ct_2d", "tap_ct_2_5d", "tap_ct_3d",
                      "curia_2", "curia_1", "tangerine",
                      "colipri", "ct_clip", "merlin", "ct_fm",
                      "levljepa_ct_raw", "levljepa_ct_pooled",
                      "levljepa_ct_raw_lr1e5", "levljepa_ct_pooled_lr1e5"]


# ---------------------------------------------------------------------------
# Preprocessing helpers (operate on raw-HU torch volumes of shape (D, H, W))
# ---------------------------------------------------------------------------
def _as_tensor(volume_hu):
    if isinstance(volume_hu, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(volume_hu)).float()
    else:
        t = volume_hu.float()
    if t.ndim != 3:
        raise ValueError(f"Expected (D,H,W) volume, got shape {tuple(t.shape)}")
    return t


def _resize_3d(vol, target):
    """Trilinear resize (D,H,W) -> target. Replaces affine-based resampling."""
    x = vol.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
    x = F.interpolate(x, size=tuple(target), mode="trilinear", align_corners=False)
    return x[0, 0]


def _crop_or_pad_3d(vol, target, pad_value=0.0):
    """Center crop/pad (D,H,W) -> target, filling with pad_value."""
    out = torch.full(tuple(target), float(pad_value), dtype=vol.dtype)
    d, h, w = vol.shape
    td, th, tw = target
    d0 = max((d - td) // 2, 0); h0 = max((h - th) // 2, 0); w0 = max((w - tw) // 2, 0)
    de, he, we = min(d0 + td, d), min(h0 + th, h), min(w0 + tw, w)
    src = vol[d0:de, h0:he, w0:we]
    sd, sh, sw = src.shape
    pd0 = (td - sd) // 2; ph0 = (th - sh) // 2; pw0 = (tw - sw) // 2
    out[pd0:pd0 + sd, ph0:ph0 + sh, pw0:pw0 + sw] = src
    return out


def _foreground_crop(vol, thr=0.0):
    """Tight bounding box of vol > thr (replicates MONAI CropForeground default
    select_fn x>0 on raw HU, as CT-FM's native pipeline applies)."""
    mask = vol > thr
    if not mask.any():
        return vol
    ds, hs, ws = torch.where(mask)
    return vol[ds.min():ds.max() + 1, hs.min():hs.max() + 1, ws.min():ws.max() + 1]


_OPPOSITE = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}
HU_RANGE = (-1024.0, 3071.0)      # clipped first so CT-RATE's -8192 fill cannot bleed


def _reorient(vol, spacing, src, dst):
    """Permute/flip a 3-axis tensor from axis code `src` to `dst`; returns (vol, spacing)."""
    perm, flips = [], []
    for want in dst:
        hit = [a for a, c in enumerate(src) if c in (want, _OPPOSITE[want])]
        if len(hit) != 1:
            raise ValueError(f"cannot map axis code {src} onto {dst}")
        perm.append(hit[0])
        flips.append(src[hit[0]] != want)
    vol = vol.permute(*perm)
    dims = [i for i, f in enumerate(flips) if f]
    if dims:
        vol = torch.flip(vol, dims)
    return vol.contiguous(), tuple(float(spacing[a]) for a in perm)


def _resample_to_spacing(vol, spacing, target):
    """Separable linear resampling to `target` mm per axis, keeping the physical
    center (no anti-aliasing, as TorchIO Resample / MONAI Spacing). Output size
    per axis is round(n * s / t)."""
    x = vol
    for ax in range(3):
        n = x.shape[ax]
        n_out = max(1, int(np.floor(n * spacing[ax] / target[ax] + 0.5)))
        if n == 1:
            x = x.index_select(ax, torch.zeros(n_out, dtype=torch.long, device=x.device))
            continue
        step = target[ax] / spacing[ax]
        u = (n - 1) / 2.0 - (n_out - 1) / 2.0 * step + step * torch.arange(
            n_out, dtype=torch.float64, device=x.device)
        u = u.clamp(0.0, n - 1.0)
        i0 = torch.floor(u).long().clamp(max=n - 2)
        shape = [1, 1, 1]
        shape[ax] = n_out
        w = (u - i0).to(x.dtype).reshape(shape)
        a = x.index_select(ax, i0)
        x = a + (x.index_select(ax, i0 + 1) - a) * w
    return x.contiguous()


def _center_crop_or_pad(vol, target, fill, split):
    """Centered crop/pad to `target`. With d = |n - t| voxels to remove or add,
    split="torchio" (TorchIO CropOrPad) puts ceil(d/2) at the start;
    split="floor" (MONAI SpatialPad + CenterSpatialCrop, CT-CLIP) floor(d/2)."""
    out = torch.full(tuple(target), float(fill), dtype=vol.dtype, device=vol.device)
    src, dst = [], []
    for n, t in zip(vol.shape, target):
        d = abs(n - t)
        k = (d + 1) // 2 if split == "torchio" else d // 2
        if n >= t:
            src.append(slice(k, k + t)); dst.append(slice(0, t))
        else:
            src.append(slice(0, n)); dst.append(slice(k, k + n))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def _native_volume(volume_hu, geometry, code, device, clip=HU_RANGE):
    """Raw-HU stored volume -> HU tensor on `device` in axis code `code`, plus its spacing."""
    src_code, spacing = geometry
    if len(spacing) != 3 or not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError(f"Invalid voxel spacing: {spacing}")
    vol = _as_tensor(volume_hu).to(device)
    vol = torch.clamp(vol, *clip)
    return _reorient(vol, spacing, src_code, code)


def _flatten_tokens(emb, embed_dim):
    """Normalize a backbone output to (B, N, C) and return (N, C).

    Handles both channel-first (B,C,D,H,W)/(B,C,N) and channel-last layouts.
    """
    if emb.ndim == 5:
        b = emb.shape[0]
        if emb.shape[1] == embed_dim:            # (B,C,D,H,W)
            emb = emb.permute(0, 2, 3, 4, 1)
        elif emb.shape[-1] != embed_dim:
            raise RuntimeError(f"Cannot locate {embed_dim}-d channel in shape {tuple(emb.shape)}")
        emb = emb.reshape(b, -1, embed_dim)
    elif emb.ndim == 4:
        b = emb.shape[0]
        if emb.shape[1] == embed_dim:            # (B,C,N)
            emb = emb.permute(0, 2, 1)
        elif emb.shape[-1] != embed_dim:
            raise RuntimeError(f"Cannot locate {embed_dim}-d channel in shape {tuple(emb.shape)}")
        emb = emb.reshape(b, -1, embed_dim)
    elif emb.ndim == 3:                          # (B,N,C) or (B,C,N)
        if emb.shape[-1] != embed_dim and emb.shape[1] == embed_dim:
            emb = emb.permute(0, 2, 1)
    else:
        raise RuntimeError(f"Unexpected embedding ndim {emb.ndim}, shape {tuple(emb.shape)}")
    if emb.shape[-1] != embed_dim:
        raise RuntimeError(
            f"Embedding dim {emb.shape[-1]} != expected {embed_dim} (shape {tuple(emb.shape)})"
        )
    return emb[0]  # (N, C)


# ---------------------------------------------------------------------------
# Per-family loaders (lazy imports so the module loads without all deps)
# ---------------------------------------------------------------------------
def _load_2d_hf(spec, attn_implementation=None):
    from transformers import AutoModel, AutoImageProcessor

    path = spec["weights"]
    kw = {}
    if attn_implementation is not None:
        kw["attn_implementation"] = attn_implementation
    print(f"[Backbone] Loading 2D HF model from {path}"
          + (f" (attn_implementation={attn_implementation})" if attn_implementation else ""))
    model = AutoModel.from_pretrained(path, **kw).eval()
    processor = AutoImageProcessor.from_pretrained(path, use_fast=spec.get("processor_use_fast", False))
    spec["_processor"] = processor
    return model


def _load_2d_cls(spec, model_key):
    """DALE-CT / Finetuned-DINOv2 backbones via ctbench.backbones.hf_loader.

    Merges the hf_loader spec (backbone_type, patch_size, register count,
    per-model HU normalization stats) into the benchmark spec so the
    extractor can run the cropped_256 preprocessing with the right stats.
    """
    from ctbench.backbones import hf_loader

    hf_key = spec.get("hf_key", model_key)
    if "weights_path" in spec:
        hf_loader.BACKBONE_SPECS[hf_key]["weights_path"] = spec["weights_path"]
    model, hf_spec = hf_loader.load_backbone(hf_key)
    for k in ("backbone_type", "patch_size", "num_register_tokens",
              "clip_min", "clip_max", "mean_hu", "std_hu"):
        if k in hf_spec and k not in spec:
            spec[k] = hf_spec[k]
    return model


def _load_colipri(spec):
    import colipri

    print(f"[Backbone] Loading COLIPRI from {spec['weights']}")
    # image_only=True drops the text encoder; load_checkpoint_and_dispatch ignores
    # the unused text_encoder.* keys. If this ever rejects, the documented fallback
    # is to instantiate dynamic_network_architectures.Primus directly (see README).
    model = colipri.get_model(checkpoint_path=spec["weights"], image_only=True)
    return model


def _load_levljepa_ct(spec):
    """Load our trained LeVLJEPA-CT encoder (Primus-M arch == COLIPRI) from a
    Lightning .ckpt. Builds the encoder via the vendored
    ``ctbench.backbones.levljepa_ct_encoder`` and loads the
    ``model.vision_encoder.*`` subset; the same encoder serves both the raw and
    pooled extract variants (dispatched at extract time by ``spec["pool"]``)."""
    from ctbench.backbones.levljepa_ct_encoder import (
        LeVLJEPACTEncoder,
        load_levljepa_ct_weights,
    )

    print(f"[Backbone] Loading LeVLJEPA-CT from {spec['weights']}")
    enc = LeVLJEPACTEncoder()
    load_levljepa_ct_weights(enc, spec["weights"])
    return enc


def _load_ctclip(spec):
    from transformer_maskgit import CTViT

    print(f"[Backbone] Loading CT-CLIP from {spec['weights']}")
    enc = CTViT(
        dim=512,
        codebook_size=8192,
        image_size=480,
        patch_size=20,
        temporal_patch_size=10,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
    )
    ckpt = torch.load(spec["weights"], map_location="cpu")
    sd = _extract_ctclip_visual(ckpt)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    print(f"[CT-CLIP] load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected keys")
    return enc


def _extract_ctclip_visual(ckpt):
    """Pull the visual_transformer state_dict out of a CT-CLIP_v2.pt checkpoint.

    The full checkpoint may be a flat state_dict with 'visual_transformer.*'
    keys, a nested {'visual_transformer': {...}, ...}, or already visual-only.
    """
    if isinstance(ckpt, dict) and "visual_transformer" in ckpt and isinstance(ckpt["visual_transformer"], dict):
        return ckpt["visual_transformer"]
    if isinstance(ckpt, dict) and any(k.startswith("visual_transformer.") for k in ckpt):
        return {k[len("visual_transformer."):]: v for k, v in ckpt.items() if k.startswith("visual_transformer.")}
    return ckpt  # assume already visual-only


def _load_tapct(spec):
    """TAP-CT: HF AutoModel with trust_remote_code from a local snapshot dir.
    Normalization is applied by the extractor so the shared body-crop geometry
    can be used with the model's native statistics."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(spec["weights"], trust_remote_code=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _load_curia(spec):
    """Curia: a standard transformers Dinov2Model checkpoint (single-channel).
    No trust_remote_code needed for the model; the custom processor is
    replicated in the extractor (optional clamp-min air, per-image z-score)."""
    from transformers import Dinov2Model
    model = Dinov2Model.from_pretrained(spec["weights"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _extract_curia_slices(model, spec, slices, device, batch_size=32):
    """slices: float32 tensor [D, S, S] raw HU at the model's input size.
    Applies Curia's contract per slice and returns (cls [D,C], patch [D,G*G,C])."""
    import torch as _t
    x = slices
    if spec.get("hu_clip_min") is not None:
        x = _t.clamp_min(x, spec["hu_clip_min"])
    mean = x.mean(dim=(1, 2), keepdim=True)
    std = x.std(dim=(1, 2), keepdim=True).clamp_min(spec.get("eps", 1e-6))
    x = (x - mean) / std
    cls_out, patch_out = [], []
    with _t.no_grad():
        for i in range(0, x.shape[0], batch_size):
            b = x[i:i + batch_size].unsqueeze(1).to(device)     # [b,1,512,512]
            h = model(pixel_values=b).last_hidden_state          # [b,1+G*G,C]
            cls_out.append(h[:, 0, :].float().cpu())
            patch_out.append(h[:, 1:, :].float().cpu())
    return (_t.cat(cls_out).numpy().astype("float32"),
            _t.cat(patch_out).numpy().astype("float32"))


def _extract_curia_volume(model, spec, volume_hu, device):
    """Per-slice CLS bag for the MIL path: full slice, no body crop, resized to
    the model's input size, Curia normalization."""
    import torch as _t
    import torch.nn.functional as _F
    vol = _as_tensor(volume_hu).cpu()
    size = spec["input_size"]
    vol = _F.interpolate(vol.unsqueeze(1), size=(size, size),
                         mode="bilinear", align_corners=False).squeeze(1)
    cls, _ = _extract_curia_slices(model, spec, vol, device)
    return cls


def _load_tangerine(spec):
    """Tangerine (3D-MAE-MedImaging): the authors' models_vit.vit_large_patch16_yo
    built with global_pool=False so the encoder's trained final LayerNorm is
    kept -- models_mae.forward_encoder applies it, so post-norm tokens are the
    faithful frozen-encoder output. (The authors' own extract script defaults
    to global_pool=True, which deletes that trained norm; we do not follow it.)
    Decoder weights in the MAE checkpoint are dropped; every encoder parameter
    must load or this raises."""
    import sys as _sys
    import torch as _t
    code_dir = spec["code_dir"]
    if code_dir not in _sys.path:
        _sys.path.insert(0, code_dir)
    import models_vit as _models_vit
    model = _models_vit.vit_large_patch16_yo(
        num_classes=0, drop_path_rate=0.0, global_pool=False,
        img_size=spec["input_size"])
    ckpt = _t.load(spec["weights"], map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model_sd = model.state_dict()
    filtered = {k: v for k, v in sd.items()
                if k in model_sd and model_sd[k].shape == v.shape}
    missing = [k for k in model_sd if k not in filtered]
    if missing:
        raise RuntimeError(f"Tangerine checkpoint is missing encoder keys: {missing[:8]}")
    model.load_state_dict(filtered, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _tangerine_resample(hu, size, workers=None):
    """SimpleITK-equivalent BSpline resample of a raw-HU volume to
    (size, size, size): output index i maps to input index i * (in/out) per
    axis (origin-anchored, physical extent preserved), interpolating cubic
    B-spline -- matching the authors' resample_ct_volume (sitkBSpline).
    The spline prefilter runs once; output fills in z-slabs across threads
    (scipy releases the GIL)."""
    import numpy as _np
    import os as _os
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage as _ndi
    if workers is None:
        workers = min(16, _os.cpu_count() or 8)
    filt = _ndi.spline_filter(_np.ascontiguousarray(hu, dtype=_np.float32),
                              order=3, output=_np.float32)
    D, H, W = hu.shape
    zs = _np.arange(size, dtype=_np.float32) * (D / size)
    ys = _np.arange(size, dtype=_np.float32) * (H / size)
    xs = _np.arange(size, dtype=_np.float32) * (W / size)
    yy, xx = _np.meshgrid(ys, xs, indexing="ij")
    out = _np.empty((size, size, size), dtype=_np.float32)

    def fill(a, b):
        n = b - a
        coords = _np.empty((3, n, size, size), dtype=_np.float32)
        coords[0] = zs[a:b, None, None]
        coords[1] = yy[None]
        coords[2] = xx[None]
        _ndi.map_coordinates(filt, coords, output=out[a:b], order=3,
                             prefilter=False, mode="nearest")

    step = (size + workers - 1) // workers
    slabs = [(i, min(i + step, size)) for i in range(0, size, step)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda ab: fill(*ab), slabs))
    return out


def _tangerine_tokens(model, x):
    """[B,1,D,H,W] -> [B, 1+G^3, C]: mirrors models_mae.forward_encoder at
    mask_ratio 0 (patch_embed, +pos, blocks, final norm). CLS at index 0;
    patch tokens row-major over (D', H', W')."""
    import torch as _t
    B = x.shape[0]
    t = model.patch_embed(x)
    cls = model.cls_token.expand(B, -1, -1)
    t = _t.cat((cls, t), dim=1)
    t = t + model.pos_embed
    t = model.pos_drop(t)
    for blk in model.blocks:
        t = blk(t)
    return model.norm(t)


def _tangerine_forward_volume(model, spec, volume_hu, device):
    """Raw-HU volume -> (cls [C], patch [G^3, C]) float32, full contract."""
    import numpy as _np
    import torch as _t
    hu = volume_hu.cpu().numpy() if isinstance(volume_hu, _t.Tensor) else _np.asarray(volume_hu)
    size = spec["input_size"]
    vol = _tangerine_resample(hu, size)
    lo, hi = spec["hu_clip"]
    vol = (_np.clip(vol, lo, hi) - lo) / (hi - lo)
    x = _t.from_numpy(vol)[None, None].to(device)
    use_cuda = _t.device(device).type == "cuda"
    with _t.no_grad(), _t.autocast("cuda", dtype=_t.bfloat16, enabled=use_cuda):
        tokens = _tangerine_tokens(model, x)
    tokens = tokens.float().cpu()
    return tokens[0, 0, :].numpy(), tokens[0, 1:, :].numpy()


def _extract_tangerine(model, spec, volume_hu, device):
    """MIL bag for the benchmark arm: the full 16^3 patch-token grid,
    [4096, 1024] float32 (same convention as the other full-volume 3D
    models, which store their complete token grids)."""
    _, patch = _tangerine_forward_volume(model, spec, volume_hu, device)
    return patch


def _load_merlin(spec):
    """Load Merlin's i3_resnet image encoder from a mounted .pt (offline).

    Builds the bare I3ResNet (3D ResNet-152) the way merlin-vlm's ImageEncoder
    does, then loads only the ``encode_image.i3_resnet.*`` weights from the
    checkpoint -- stripping that prefix so the keys line up with the bare encoder.
    This avoids ``Merlin(ImageEmbedding=True)``, whose constructor always pulls
    Clinical-Longformer from the HF Hub (unreachable on offline compute nodes) and
    auto-downloads the .pt to a site-packages cache. Verified from the merlin-vlm
    source (merlin/models/{i3res,build,load}.py); smoke-test-gated.
    """
    import copy
    import torchvision
    from merlin.models import i3res

    weights_path = spec["weights"]
    print(f"[Backbone] Loading Merlin i3_resnet from {weights_path} (manual, offline)")
    # resnet152(weights=None) builds the 2D architecture only -- no ImageNet
    # download; the inflated 3D weights come from the checkpoint.
    resnet2d = torchvision.models.resnet152(weights=None)
    encoder = i3res.I3ResNet(
        copy.deepcopy(resnet2d),
        class_nb=1692,          # matches merlin ImageEncoder; unused by ImageEmbedding forward
        conv_class=True,
        ImageEmbedding=True,
    )
    state_dict = torch.load(weights_path, map_location="cpu")
    prefix = "encode_image.i3_resnet."
    enc_sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
    if unexpected:
        raise RuntimeError(f"[Merlin] unexpected keys loading i3_resnet: {unexpected}")
    print(f"[Merlin] load_state_dict: {len(missing)} missing keys (unused heads if any)")
    return encoder


def _load_ctfm(spec):
    from monai.networks.nets.segresnet_ds import SegResEncoder

    print(f"[Backbone] Loading CT-FM from {spec['weights']}")
    weights = torch.load(spec["weights"], map_location="cpu")
    weights = {k.replace("encoder.", ""): v for k, v in weights.items()}  # encoder.* -> SegResEncoder
    model = SegResEncoder(
        blocks_down=(1, 2, 2, 4, 4),
        head_module=lambda x: F.adaptive_avg_pool3d(x[-1], 1).flatten(start_dim=1),  # 1 token/patch
    )
    missing, unexpected = model.load_state_dict(weights, strict=False)
    print(f"[CT-FM] load_state_dict: {len(missing)} missing {sorted(missing)[:5]}, "
          f"{len(unexpected)} unexpected {sorted(unexpected)[:5]}")
    return model


def load_benchmark_model(model_key, device=None, spec_override=None, attn_implementation=None):
    """Load a frozen benchmark backbone by key.

    Args:
        model_key: one of ALL_BENCHMARK_KEYS.
        device: torch device to place the model on.
        spec_override: optional dict of spec keys to override (e.g. site
            weights paths from the config); merged on top of
            BENCHMARK_SPECS[model_key].
        attn_implementation: forwarded to the 2D HF loader only (e.g. "eager" to
            materialize attentions for output_attentions=True; 2D HF defaults to
            "sdpa" which silently ignores it). Ignored for other families.

    Returns:
        (model, spec) where model is a frozen .eval() nn.Module (on `device` if
        given) and spec is a copy of BENCHMARK_SPECS[model_key] with overrides
        applied (2D HF specs also carry an attached "_processor").
    """
    if model_key not in BENCHMARK_SPECS:
        raise ValueError(
            f"Unknown model_key '{model_key}'. Must be one of: {list(BENCHMARK_SPECS.keys())}"
        )
    spec = dict(BENCHMARK_SPECS[model_key])
    if spec_override:
        for k, v in dict(spec_override).items():
            spec[k] = v
    family = spec["family"]

    if family == "2d_hf":
        model = _load_2d_hf(spec, attn_implementation=attn_implementation)
    elif family == "2d_cls":
        model = _load_2d_cls(spec, model_key)
    elif family == "3d_colipri":
        model = _load_colipri(spec)
    elif family == "3d_levljepa_ct":
        model = _load_levljepa_ct(spec)
    elif family == "3d_ctclip":
        model = _load_ctclip(spec)
    elif family == "2d_tapct":
        model = _load_tapct(spec)
    elif family == "2d_curia":
        model = _load_curia(spec)
    elif family == "3d_mae":
        model = _load_tangerine(spec)
    elif family == "3d_merlin":
        model = _load_merlin(spec)
    elif family == "3d_ctfm":
        model = _load_ctfm(spec)
    else:
        raise ValueError(f"Unknown family: {family}")

    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    if device is not None:
        model = model.to(device)
    print(f"[Backbone] {spec['display_name']} loaded (embed_dim={spec['embed_dim']}, family={family})")
    return model, spec


# ---------------------------------------------------------------------------
# Per-family feature extraction (each applies its model's native preprocessing)
# ---------------------------------------------------------------------------
def _extract_2d_hf(model, spec, volume_hu, device):
    from PIL import Image

    processor = spec["_processor"]
    win_min, win_max = spec["hu_window"]
    # .cpu(): accelerate's prepared DataLoader auto-moves batches to the device
    # (device_placement=True), so volume_hu may arrive on cuda:0. The per-slice
    # windowing + PIL work below is CPU-side (model input is re-sent to `device`
    # at the processor call), so force CPU here -- vol[s].numpy() below would
    # otherwise raise "can't convert cuda:0 tensor to numpy".
    vol = _as_tensor(volume_hu).cpu()        # (D,H,W)
    n_slices = vol.shape[0]

    feats = []
    chunk = 16
    for i in range(0, n_slices, chunk):
        images = []
        for s in range(i, min(i + chunk, n_slices)):
            arr = vol[s].numpy()
            arr = np.clip(arr, win_min, win_max)
            arr = (arr - win_min) / (win_max - win_min)
            arr = (arr * 255.0).astype(np.uint8)
            images.append(Image.fromarray(arr, mode="L").convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
        # CLS is index 0 for both Dinov2 (no registers) and DINOv3 (registers follow CLS).
        cls = out.last_hidden_state[:, 0, :]
        feats.append(cls.float().cpu())
    feats = torch.cat(feats, dim=0).numpy().astype(np.float32)   # (n_slices, embed_dim)
    return feats


def _extract_2d_cls(model, spec, volume_hu, device, slice_batch_size=256):
    """Per-slice CLS bag with the paper's cropped_256 preprocessing.

    Body-crops each slice batch to a square ROI, resizes to 256, normalizes
    with the model's own HU stats, and returns the per-slice CLS tokens.
    No patch-aligned second resize: the published protocol feeds 256 directly
    (patch-14 models floor to an 18x18 grid inside the patch conv).
    """
    from ctbench.dense.extract_2d import Cropped256Preprocessor
    from ctbench.backbones.hf_loader import extract_cls_token

    pre = Cropped256Preprocessor(
        clip_min=spec.get("clip_min", -997.0),
        clip_max=spec.get("clip_max", 888.0),
        mean_hu=spec.get("mean_hu", -142.39),
        std_hu=spec.get("std_hu", 360.97),
    )
    aligned = None

    vol = _as_tensor(volume_hu).float().cpu()       # (D, H, W)
    n_slices = vol.shape[0]
    feats = []
    for i in range(0, n_slices, slice_batch_size):
        chunk = vol[i:i + slice_batch_size].unsqueeze(1).to(device)   # (B,1,H,W)
        processed = pre.process(chunk, target_size=256, patch_aligned_target=aligned)
        cls = extract_cls_token(
            model, processed, spec["backbone_type"], spec["num_register_tokens"]
        )
        feats.append(cls.float().cpu())
    return torch.cat(feats, dim=0).numpy().astype(np.float32)         # (D, embed_dim)


def _extract_tapct_slices(model, spec, slices_224, device, batch_size=128):
    """slices_224: float32 tensor [D, 224, 224] of RAW-HU body-cropped slices.
    Applies TAP-CT's own clip + z-score; returns (cls [D,C], patch [D,196,C]).
    Token layout is [CLS, register*4, patches]."""
    import torch as _t
    lo, hi = spec["hu_clip"]
    x = _t.clamp(slices_224, lo, hi)
    x = (x - spec["norm_mean"]) / spec["norm_std"]
    n_reg = spec.get("num_register_tokens", 0)
    cls_out, patch_out = [], []
    with _t.no_grad():
        for i in range(0, x.shape[0], batch_size):
            b = x[i:i + batch_size].unsqueeze(1).to(device)
            out = model(b)
            # TAP-CT convention: last_hidden_state is patch tokens ONLY
            # (CLS and registers already stripped by get_intermediate_layers);
            # the class token is pooler_output.
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                cls_out.append(out.pooler_output.float().cpu())
                patch_out.append(out.last_hidden_state.float().cpu())
            else:
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
                cls_out.append(h[:, 0, :].float().cpu())
                patch_out.append(h[:, 1 + n_reg:, :].float().cpu())
    return (_t.cat(cls_out).numpy().astype("float32"),
            _t.cat(patch_out).numpy().astype("float32"))


def _extract_tapct_volume(model, spec, volume_hu, device):
    """CLS bag for the MIL path.

    2D variant : per-slice forward -> [D, embed_dim] (one CLS per slice).
    2.5D / 3D  : the model takes fixed-depth (chunk_z, 224, 224) inputs, so the
                 volume is chunked along z (zero-padded at the tail) and each
                 chunk contributes its pooled class token -> [n_chunks, embed_dim].
                 A bag of chunk-level CLS vectors is the volumetric analogue of
                 the per-slice CLS bag.

    All variants mirror the 2d_hf contract (whole slice, no body crop) but use
    TAP-CT's own clip + z-score at its native 224 input size.
    """
    import torch as _t
    import torch.nn.functional as _F
    vol = _as_tensor(volume_hu).cpu()                 # (D,H,W)
    size = spec["input_size"]
    vol = _F.interpolate(vol.unsqueeze(1), size=(size, size),
                         mode="bilinear", align_corners=False).squeeze(1)

    cz = spec.get("chunk_z")
    if not cz:                                        # 2D: per-slice forward
        cls, _ = _extract_tapct_slices(model, spec, vol, device)
        return cls

    lo, hi = spec["hu_clip"]
    x = _t.clamp(vol, lo, hi)
    x = (x - spec["norm_mean"]) / spec["norm_std"]
    D = x.shape[0]
    n_chunks = (D + cz - 1) // cz
    pad = n_chunks * cz - D
    if pad:
        # pad with the normalized value of the HU floor, not raw zeros
        fill = (lo - spec["norm_mean"]) / spec["norm_std"]
        x = _t.cat([x, x.new_full((pad, size, size), fill)], dim=0)

    cls_out = []
    bs = 4
    with _t.no_grad():
        for i in range(0, n_chunks, bs):
            j = min(i + bs, n_chunks)
            b = _t.stack([x[k * cz:(k + 1) * cz] for k in range(i, j)])
            b = b.unsqueeze(1).to(device)             # [b,1,cz,224,224]
            out = model(b)
            if getattr(out, "pooler_output", None) is not None:
                cls_out.append(out.pooler_output.float().cpu())
            else:
                cls_out.append(out.last_hidden_state.float().mean(dim=1).cpu())
    return _t.cat(cls_out, dim=0).numpy().astype("float32")


def _extract_colipri(model, spec, volume_hu, device):
    vol = _as_tensor(volume_hu)
    lo, hi = spec["hu_clip"]
    size = spec["input_size"]
    vol = _resize_3d(vol, (size, size, size))         # approximates resample-to-2mm
    vol = torch.clamp(vol, lo, hi)
    vol = (vol - lo) / (hi - lo) * 2.0 - 1.0          # -> [-1, 1]
    vol = _crop_or_pad_3d(vol, (size, size, size), pad_value=-1.0)
    x = vol.unsqueeze(0).unsqueeze(0).to(device)      # (1,1,D,H,W)
    with torch.no_grad():
        emb = model.encode_image(x, project=False, pool=False, normalize=False)  # raw backbone
    tokens = _flatten_tokens(emb, spec["embed_dim"])  # (13824, 864)
    return tokens.float().cpu().numpy().astype(np.float32)


def _extract_levljepa_ct(model, spec, volume_hu, device):
    # Same architecture + preprocessing as COLIPRI (Primus-M, 192^3, HU clip
    # [-1000,1000] -> [-1,1]); differs only in the forward call, dispatched by
    # spec["pool"]: raw backbone tokens (project=False,pool=False -> (13824,864))
    # or trained pooled vector (project=True,pool=True -> (1,768)).
    vol = _as_tensor(volume_hu)
    lo, hi = spec["hu_clip"]
    size = spec["input_size"]
    vol = _resize_3d(vol, (size, size, size))         # approximates resample-to-2mm
    vol = torch.clamp(vol, lo, hi)
    vol = (vol - lo) / (hi - lo) * 2.0 - 1.0          # -> [-1, 1]
    vol = _crop_or_pad_3d(vol, (size, size, size), pad_value=-1.0)
    x = vol.unsqueeze(0).unsqueeze(0).to(device)      # (1,1,D,H,W)
    pool = spec["pool"]
    with torch.no_grad():
        emb = model(x, project=pool, pool=pool)
    if pool:
        feats = emb.reshape(-1, spec["embed_dim"])    # (1, 768)
    else:
        feats = _flatten_tokens(emb, spec["embed_dim"])  # (13824, 864)
    return feats.float().cpu().numpy().astype(np.float32)


def _extract_ctclip(model, spec, volume_hu, device):
    vol = _as_tensor(volume_hu)
    lo, hi = spec["hu_clip"]
    shape = spec["input_shape"]                       # (D,H,W)
    vol = torch.clamp(vol, lo, hi)
    vol = _resize_3d(vol, shape)
    vol = vol / 1000.0                                # clipped [-1000,1000] -> [-1,1]
    vol = _crop_or_pad_3d(vol, shape, pad_value=spec["pad_value"])
    x = vol.unsqueeze(0).unsqueeze(0).to(device)      # (1,1,D,H,W)
    with torch.no_grad():
        tokens = model(x, return_encoded_tokens=True)
    tokens = _flatten_tokens(tokens, spec["embed_dim"])  # (13824, 512)
    return tokens.float().cpu().numpy().astype(np.float32)


def _extract_merlin(model, spec, volume_hu, device):
    vol = _as_tensor(volume_hu)                       # (D, H, W); D = slices (z)
    lo, hi = spec["hu_clip"]
    shape = spec["input_shape"]                       # (D,H,W) post-permute; 160 = slice axis
    # i3_resnet treats the LAST input axis as the temporal/frame dim (forward
    # permutes 0,1,4,2,3; conv1 kernel is (3,7,7)). Native input is
    # (B,1,224,224,160) with 160 = z (slices), so move the volume's slice axis
    # (D) to last before resizing so it becomes the 160-wide temporal dim.
    vol = vol.permute(1, 2, 0)                        # (H, W, D_slices)
    vol = _resize_3d(vol, shape)                      # (224, 224, 160)
    vol = torch.clamp(vol, lo, hi)
    vol = (vol - lo) / (hi - lo)                      # -> [0, 1]
    vol = _crop_or_pad_3d(vol, shape, pad_value=0.0)
    x = vol.unsqueeze(0).unsqueeze(0).to(device)      # (1,1,224,224,160)
    with torch.no_grad():
        out = model(x)
    # encoder returns (1, B, 2048) -- one pooled token per volume.
    emb = out[0] if isinstance(out, (tuple, list)) else out
    emb = emb.reshape(-1, spec["embed_dim"])          # (1, 2048)
    return emb.float().cpu().numpy().astype(np.float32)


def _extract_ctfm(model, spec, volume_hu, device):
    from monai.inferers import SlidingWindowSplitter

    vol = _as_tensor(volume_hu)
    lo, hi = spec["hu_clip"]
    vol = _foreground_crop(vol, 0.0)                  # native CropForeground (x>0 on raw HU)
    vol = torch.clamp(vol, lo, hi)
    vol = (vol - lo) / (hi - lo)                      # -> [0, 1]
    x = vol.unsqueeze(0).unsqueeze(0)                 # (1,1,D,H,W)

    splitter = SlidingWindowSplitter(spec["patch_size"], spec["overlap"])

    def _to_5d(p):
        while p.ndim < 5:
            p = p.unsqueeze(0)
        while p.ndim > 5:
            p = p.squeeze(0)
        return p  # (1, 1, pd, ph, pw) = (B=1, C=1, D, H, W)

    patches = []
    for item in splitter(x):
        p = item[0] if isinstance(item, (tuple, list)) else item
        patches.append(_to_5d(p))

    feats = []
    bs = spec["batch_size"]
    with torch.no_grad():
        for i in range(0, len(patches), bs):
            batch = torch.cat(patches[i:i + bs], dim=0).to(device)   # (b, 1, pd, ph, pw)
            out = model(batch)                                        # (b, 512) -- 1 token/patch
            feats.append(out.float().cpu())
    feats = torch.cat(feats, dim=0)                                   # (N_patches, 512)

    cap = spec.get("max_tokens")
    if cap and feats.shape[0] > cap:
        feats = feats[:cap]
    return feats.numpy().astype(np.float32)


def _colipri_native_input(volume_hu, geometry, device):
    # colipri 0.1.2+ processor (configs/config.yaml orientation RAS; image_transform
    # default.yaml): ToOrientation(RAS) -> Resample(2 mm, linear) -> Clamp(-1000, 1000)
    # -> RescaleIntensity([-1, 1]) -> CropOrPad(192, padding_mode="minimum": the
    # minimum after scaling; TorchIO puts the odd voxel at the start). colipri
    # 0.1.0/0.1.1 used SAR; the "SAR+" in its model card predates that fix.
    vol, sp = _native_volume(volume_hu, geometry, "RAS", device)
    vol = _resample_to_spacing(vol, sp, (2.0, 2.0, 2.0))
    vol = torch.clamp(vol, -1000.0, 1000.0) / 1000.0
    vol = _center_crop_or_pad(vol, (192, 192, 192), float(vol.min()), "torchio")
    return vol[None, None]


def _ctclip_native_input(volume_hu, geometry, device):
    # CT-CLIP a2a155c data_inference_nii.py:97-161 (the zero-shot loader): clip
    # [-1000, 1000] -> trilinear F.interpolate to (1.5, 0.75, 0.75) mm on (S, L, P),
    # size int(n * s / t) -> /1000 -> center crop/pad (floor split) to (240, 480, 480),
    # pad -1. The official loader keeps the file order; here every volume is put in
    # CT-RATE's head-first order SLP (feet-first CT-RATE and RAD-ChestCT reoriented).
    vol, sp = _native_volume(volume_hu, geometry, "SLP", device, clip=(-1000.0, 1000.0))
    tgt = (1.5, 0.75, 0.75)
    size = tuple(int(n * s / t) for n, s, t in zip(vol.shape, sp, tgt))
    vol = F.interpolate(vol[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
    vol = vol / 1000.0
    vol = _center_crop_or_pad(vol, (240, 480, 480), -1.0, "floor")
    return vol[None, None]


def _merlin_native_input(volume_hu, geometry, device):
    # Merlin e1552df merlin/data/monai_transforms.py:13-29: Orientationd(RAS) ->
    # Spacingd(1.5, 1.5, 3) -> ScaleIntensityRanged(-1000, 1000 -> 0, 1, clip) ->
    # SpatialPadd(224, 224, 160; symmetric, 0) -> CenterSpatialCropd (floor split).
    # Input (B, 1, 224, 224, 160): S last, the i3_resnet temporal axis.
    vol, sp = _native_volume(volume_hu, geometry, "RAS", device)
    vol = _resample_to_spacing(vol, sp, (1.5, 1.5, 3.0))
    vol = (torch.clamp(vol, -1000.0, 1000.0) + 1000.0) / 2000.0
    vol = _center_crop_or_pad(vol, (224, 224, 160), 0.0, "floor")
    return vol[None, None]


def _ctfm_native_input(volume_hu, geometry, device):
    # CT-FM f58c89a7 scripts/3d_mir_generate_embeddings.py and feature_extractor.py
    # (as the pretraining config): Orientation(SPL) -> Spacing(3, 1, 1) ->
    # CropForeground(HU > 0, before scaling) -> ScaleIntensityRange(-1024, 2048 -> 0, 1,
    # clip). The caller cuts (24, 128, 128) windows at the spec's overlap.
    vol, sp = _native_volume(volume_hu, geometry, "SPL", device)
    vol = _resample_to_spacing(vol, sp, (3.0, 1.0, 1.0))
    vol = _foreground_crop(vol, 0.0)
    vol = (torch.clamp(vol, -1024.0, 2048.0) + 1024.0) / 3072.0
    return vol[None, None]


def _extract_native(model, spec, volume_hu, geometry, device):
    """Native-preprocessing forward for the four 3D comparators."""
    family = spec["family"]
    with torch.no_grad():
        if family == "3d_colipri":
            x = _colipri_native_input(volume_hu, geometry, device)
            emb = model.encode_image(x, project=False, pool=False, normalize=False)
            return _flatten_tokens(emb, spec["embed_dim"]).float().cpu().numpy().astype(np.float32)
        if family == "3d_ctclip":
            x = _ctclip_native_input(volume_hu, geometry, device)
            tokens = model(x, return_encoded_tokens=True)   # post-VQ, as CT-CLIP's own image path
            return _flatten_tokens(tokens, spec["embed_dim"]).float().cpu().numpy().astype(np.float32)
        if family == "3d_merlin":
            out = model(_merlin_native_input(volume_hu, geometry, device))
            emb = out[0] if isinstance(out, (tuple, list)) else out
            return emb.reshape(-1, spec["embed_dim"]).float().cpu().numpy().astype(np.float32)
        if family == "3d_ctfm":
            from monai.inferers import SlidingWindowSplitter
            x = _ctfm_native_input(volume_hu, geometry, device)
            splitter = SlidingWindowSplitter(spec["patch_size"], spec["overlap"])
            patches = [(p[0] if isinstance(p, (tuple, list)) else p) for p in splitter(x)]
            feats, bs = [], spec["batch_size"]
            for i in range(0, len(patches), bs):            # every window: no token cap
                feats.append(model(torch.cat(patches[i:i + bs], dim=0)).float().cpu())
            return torch.cat(feats, dim=0).numpy().astype(np.float32)
    raise ValueError(f"native_preproc is not implemented for family {family}")


def extract_volume_features(model, spec, volume_hu, device, geometry=None):
    """Run a frozen benchmark backbone on one raw-HU volume -> (seq, D) float32.

    Args:
        model: frozen backbone from load_benchmark_model.
        spec: the spec dict returned by load_benchmark_model.
        volume_hu: raw-HU volume, shape (D, H, W) (numpy or torch).
        device: torch device for the forward pass.
        geometry: (axis code, spacing in mm per stored axis) for native preprocessing.

    Returns:
        np.ndarray of shape (seq, embed_dim), float32 -- the per-volume token
        bag consumed by the error_bars MIL probe.
    """
    family = spec["family"]
    if spec.get("native_preproc"):
        # geometry: (axis code, spacing in mm per stored axis) from the data loader.
        if geometry is None:
            raise ValueError(f"[{spec['display_name']}] native_preproc needs the volume geometry")
        feats = _extract_native(model, spec, volume_hu, geometry, device)
    elif family == "2d_hf":
        feats = _extract_2d_hf(model, spec, volume_hu, device)
    elif family == "2d_cls":
        feats = _extract_2d_cls(model, spec, volume_hu, device)
    elif family == "2d_tapct":
        feats = _extract_tapct_volume(model, spec, volume_hu, device)
    elif family == "2d_curia":
        feats = _extract_curia_volume(model, spec, volume_hu, device)
    elif family == "3d_mae":
        feats = _extract_tangerine(model, spec, volume_hu, device)
    elif family == "3d_colipri":
        feats = _extract_colipri(model, spec, volume_hu, device)
    elif family == "3d_levljepa_ct":
        feats = _extract_levljepa_ct(model, spec, volume_hu, device)
    elif family == "3d_ctclip":
        feats = _extract_ctclip(model, spec, volume_hu, device)
    elif family == "3d_merlin":
        feats = _extract_merlin(model, spec, volume_hu, device)
    elif family == "3d_ctfm":
        feats = _extract_ctfm(model, spec, volume_hu, device)
    else:
        raise ValueError(f"Unknown family: {family}")

    if feats.ndim != 2 or feats.shape[1] != spec["embed_dim"]:
        raise RuntimeError(
            f"[{spec['display_name']}] expected (seq, {spec['embed_dim']}), got {feats.shape}"
        )
    return feats
