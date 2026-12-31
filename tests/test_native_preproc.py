"""CPU checks for the 3D inputs and embedding paths in the JMI comparison."""
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from ctbench import embed
from ctbench.backbones import loader


CONFIGS = Path(__file__).parents[1] / "configs"
MODELS = ("colipri", "ct_clip", "merlin", "ct_fm")


def test_embedding_and_probe_paths_match(tmp_path, monkeypatch):
    monkeypatch.setenv("CTBENCH_FEATURES_ROOT", str(tmp_path))
    cfg = OmegaConf.load(CONFIGS / "benchmark_embeddings.yaml")
    probes = OmegaConf.load(CONFIGS / "error_bars.yaml")
    for key in (*MODELS, "dale_ct_u"):
        for split in embed.VALID_SPLITS:
            path = embed.embedding_dir(cfg, key, split)
            assert path == probes.models[key][split]
            folder = "benchmark_3d_native" if key in MODELS else "benchmark"
            assert Path(path) == tmp_path / folder / key / split
    assert embed.load_geometry(cfg.splits.rad)("scan") == ("IPL", (0.8,) * 3)


def test_ctrate_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv("CTBENCH_DATA_ROOT", str(tmp_path))
    meta = tmp_path / "CT-RATE/dataset/metadata"
    meta.mkdir(parents=True)
    cfg = OmegaConf.load(CONFIGS / "benchmark_embeddings.yaml")
    for split, prefix in [("ctrate_train", "train"), ("ctrate_valid", "validation")]:
        (meta / f"{prefix}_metadata.csv").write_text(
            'VolumeName,XYSpacing,ZSpacing,PatientPosition\n'
            'head.nii.gz,"[0.8, 0.7]",2.5,HFS\n'
            'feet.nii.gz,"[0.7, 0.8]",3,FFS\n'
            'missing.nii.gz,,3,HFS\n'
        )
        geometry = embed.load_geometry(cfg.splits[split])
        assert geometry("head") == ("SLP", (2.5, 0.8, 0.7))
        assert geometry("feet") == ("ILP", (3, 0.7, 0.8))
        with pytest.raises(KeyError, match="missing"):
            geometry("missing")


@pytest.mark.parametrize("key", MODELS)
def test_native_inputs(key, monkeypatch):
    # Keep the test tensors small by inspecting the grid before final padding.
    grids = {"colipri": ((192,) * 3, "torchio"),
             "ct_clip": ((240, 480, 480), "floor"),
             "merlin": ((224, 224, 160), "floor")}

    def inspect_grid(vol, target, fill, split):
        assert (target, split) == grids[key]
        return vol

    monkeypatch.setattr(loader, "_center_crop_or_pad", inspect_grid)
    spec = dict(loader.BENCHMARK_SPECS[key], native_preproc=True)
    with pytest.raises(ValueError, match="geometry"):
        loader.extract_volume_features(None, spec, torch.ones(2, 2, 2), "cpu")
    # One asymmetric volume stored in each of the three axis orders.
    vol = torch.arange(6 * 6 * 12).reshape(6, 6, 12).float() + 1
    fn = getattr(loader, f"_{spec['family'][3:]}_native_input")
    ref = fn(vol, ("SLP", (3, 1, 1)), "cpu")
    torch.testing.assert_close(fn(vol.flip(0), ("ILP", (3, 1, 1)), "cpu"), ref)
    torch.testing.assert_close(fn(vol.flip(0).transpose(1, 2), ("IPL", (3, 1, 1)), "cpu"), ref)
    shapes = {"colipri": (3, 6, 9), "ct_clip": (12, 8, 16),
              "merlin": (4, 8, 6), "ct_fm": (6, 12, 6)}
    assert ref.shape == (1, 1, *shapes[key])


def test_orientation_and_odd_voxel_rules():
    vol = torch.arange(24).reshape(2, 3, 4).float()
    ras, spacing = loader._reorient(vol, (2.5, 0.8, 0.7), "SLP", "RAS")
    torch.testing.assert_close(ras, vol.permute(1, 2, 0).flip((0, 1)))
    assert spacing == (0.8, 0.7, 2.5)
    for rule, offset in [("floor", 0), ("torchio", 1)]:
        result = loader._center_crop_or_pad(vol, (3, 2, 4), -1, rule)
        torch.testing.assert_close(result[offset:offset + 2], vol[:, offset:offset + 2])
        assert (result[2 if offset == 0 else 0] == -1).all()


def test_ctfm_keeps_every_window():
    pytest.importorskip("monai")
    spec = dict(loader.BENCHMARK_SPECS["ct_fm"], native_preproc=True, embed_dim=1,
                patch_size=(2, 2, 2), overlap=0.0, batch_size=3, max_tokens=1)
    tokens = loader.extract_volume_features(
        torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten()),
        spec, torch.full((4, 4, 4), 512.0), "cpu", geometry=("SPL", (3, 1, 1)))
    np.testing.assert_allclose(tokens, np.full((8, 1), 0.5))
