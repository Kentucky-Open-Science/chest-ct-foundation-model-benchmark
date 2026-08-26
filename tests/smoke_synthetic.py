#!/usr/bin/env python
"""Synthetic end-to-end gate for the benchmark harness. No datasets needed.

Builds fake per-volume embedding bags with a planted linear signal and runs
the real pipelines against them with a tiny protocol:

  1. volume-level: ctbench.run_benchmark select -> variance -> frozen ->
     aggregate over one toy model; asserts the aggregate lands and the
     planted signal is recovered (CT-RATE macro AUROC > 0.85);
  2. dense: ctbench.dense.probe (cls + patch) over toy embeddings and
     ground truth; asserts best_metrics.json lands with macro AUROC > 0.85.

Everything runs in a temp directory via the CTBENCH_* env vars; the shipped
configs are loaded and only shrunk (steps/seeds/grid), so the config surface
is exercised too.

Usage:  python tests/smoke_synthetic.py        (~2 min, CPU or GPU)
Exit 0 = all pass.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
RNG = np.random.default_rng(7)

EMB_DIM = 64
N_CLASSES_CT = 18
N_CLASSES_RAD = 16

CT_RATE_CLASSES = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification",
    "Hiatal hernia", "Lymphadenopathy", "Emphysema", "Atelectasis",
    "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela",
    "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]
RAD_CLASSES = [
    "Calcification", "Cardiomegaly", "Pericardial effusion", "Hiatal hernia",
    "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening", "Lymphadenopathy", "Medical material",
]

# Ground-truth linear maps for the planted signal
W_CT = RNG.normal(size=(EMB_DIM, N_CLASSES_CT))
W_RAD = RNG.normal(size=(EMB_DIM, N_CLASSES_RAD))


def make_bag(labels, w, n_slices):
    """Embedding bag whose mean carries the label signal."""
    signal = (labels * 2.0 - 1.0) @ w.T          # (EMB_DIM,)
    bag = RNG.normal(scale=1.0, size=(n_slices, EMB_DIM)) + signal
    return bag.astype(np.float32)


def write_ctrate(tmp):
    import csv
    emb_train = os.path.join(tmp, "emb", "toy", "ctrate_train")
    emb_valid = os.path.join(tmp, "emb", "toy", "ctrate_valid")
    os.makedirs(emb_train), os.makedirs(emb_valid)
    data_dir = os.path.join(tmp, "data")
    os.makedirs(data_dir, exist_ok=True)

    def emit(csv_path, emb_dir, n_patients, prefix):
        rows = []
        for p in range(n_patients):
            name = f"{prefix}_{p}_a_1"
            labels = (RNG.random(N_CLASSES_CT) < 0.3).astype(np.float32)
            np.save(os.path.join(emb_dir, name + ".npy"),
                    make_bag(labels, W_CT, int(RNG.integers(8, 16))))
            rows.append([name + ".nii.gz"] + labels.tolist())
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["VolumeName"] + CT_RATE_CLASSES)
            w.writerows(rows)

    emit(os.path.join(data_dir, "train_predicted_labels.csv"), emb_train, 60, "train")
    emit(os.path.join(data_dir, "valid_predicted_labels.csv"), emb_valid, 30, "valid")


def write_rad(tmp):
    import csv
    emb_dir = os.path.join(tmp, "emb", "toy", "rad")
    os.makedirs(emb_dir)
    rad_dir = os.path.join(tmp, "data", "RAD-ChestCT")
    os.makedirs(rad_dir, exist_ok=True)
    rows = []
    for prefix, n in (("trn", 40), ("val", 15), ("tst", 20)):
        for p in range(n):
            name = f"{prefix}{p:05d}"
            labels = (RNG.random(N_CLASSES_RAD) < 0.3).astype(np.float32)
            np.save(os.path.join(emb_dir, name + ".npy"),
                    make_bag(labels, W_RAD, int(RNG.integers(8, 16))))
            rows.append([name] + labels.tolist())
    with open(os.path.join(rad_dir, "rad_labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["NoteAcc_DEID"] + RAD_CLASSES)
        w.writerows(rows)


def shrink_error_bars_config(tmp):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(REPO, "configs", "error_bars.yaml"))
    emb = os.path.join(tmp, "emb", "toy")
    cfg.models = OmegaConf.create({
        "toy": {
            "input_dim": EMB_DIM,
            "ctrate_train": os.path.join(emb, "ctrate_train"),
            "ctrate_valid": os.path.join(emb, "ctrate_valid"),
            "rad": os.path.join(emb, "rad"),
        }
    })
    cfg.experiment.total_steps = 300
    cfg.experiment.eval_freq = 150
    cfg.experiment.input_dim = EMB_DIM
    cfg.experiment.val_patients = 10
    cfg.experiment.learning_rates = [0.03]
    cfg.experiment.pooling_schemes = ["average"]
    cfg.experiment.seeds = [0]
    cfg.experiment.num_cache_workers = 2
    cfg.bootstrap.n_resamples = 50
    path = os.path.join(tmp, "error_bars_smoke.yaml")
    OmegaConf.save(cfg, path)
    return path


def run(cmd, env):
    print("::", " ".join(cmd))
    r = subprocess.run(cmd, cwd=REPO, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return r.stdout


def volume_level(tmp, env):
    write_ctrate(tmp)
    write_rad(tmp)
    cfg = shrink_error_bars_config(tmp)
    base = [sys.executable, "-m", "ctbench.run_benchmark", "--config", cfg]
    run(base + ["--mode", "select", "--task", "ctrate", "--model", "toy"], env)
    run(base + ["--mode", "select", "--task", "rad_retrained", "--model", "toy"], env)
    run(base + ["--mode", "variance", "--task", "ctrate", "--model", "toy", "--seed", "0"], env)
    run(base + ["--mode", "variance", "--task", "rad_retrained", "--model", "toy", "--seed", "0"], env)
    run(base + ["--mode", "frozen", "--model", "toy", "--seed", "0"], env)
    run(base + ["--mode", "aggregate"], env)

    agg_dir = os.path.join(tmp, "out", "error_bars", "aggregate")
    files = os.listdir(agg_dir)
    assert files, "no aggregate outputs"
    # find the ctrate aggregate and check the planted signal was recovered
    auroc = None
    for fn in files:
        with open(os.path.join(agg_dir, fn)) as f:
            agg = json.load(f)
        blob = json.dumps(agg)
        if "toy" in blob and "ctrate" in fn:
            def find_auroc(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if "auroc" in k.lower() and isinstance(v, (int, float)):
                            return v
                        got = find_auroc(v)
                        if got is not None:
                            return got
                if isinstance(o, list):
                    for v in o:
                        got = find_auroc(v)
                        if got is not None:
                            return got
                return None
            auroc = find_auroc(agg)
    assert auroc is not None, f"no ctrate AUROC found in aggregates: {files}"
    assert auroc > 0.85, f"planted signal not recovered: ctrate AUROC {auroc:.3f}"
    print(f"[volume-level] OK — ctrate macro AUROC {auroc:.3f}, aggregates: {files}")


def dense(tmp, env):
    grid = 4
    n_vols = {"train": 24, "val": 6, "test": 10}
    emb_dir = os.path.join(tmp, "dense_emb", "toy", "cropped_256")
    gt_dir = os.path.join(tmp, "dense_gt", "rex")
    os.makedirs(emb_dir), os.makedirs(gt_dir)
    w_cls = RNG.normal(size=(EMB_DIM, 14))
    splits = {}
    for split, n in n_vols.items():
        names = [f"{split}_{i}_a_1" for i in range(n)]
        splits[split] = [n_ + ".nii.gz" for n_ in names]
        for name in names:
            d = int(RNG.integers(4, 8))
            y_cls = (RNG.random((d, 14)) < 0.3).astype(np.float32)
            cls = RNG.normal(scale=1.0, size=(d, EMB_DIM)).astype(np.float32)
            cls += ((y_cls * 2 - 1) @ w_cls.T)
            y_patch = (RNG.random((d, 14, grid, grid)) < 0.3).astype(np.float32)
            patch = RNG.normal(scale=1.0, size=(d, grid * grid, EMB_DIM)).astype(np.float32)
            patch += np.einsum("dcgh,ec->dghe", y_patch * 2 - 1, w_cls
                               ).reshape(d, grid * grid, EMB_DIM)
            np.savez(os.path.join(emb_dir, name + ".npz"), cls=cls, patch=patch)
            np.savez(os.path.join(gt_dir, name + ".nii.gz.npz"),
                     cls_labels=y_cls, patch_labels_toy=y_patch)
    with open(os.path.join(tmp, "dense_gt", "patient_splits.json"), "w") as f:
        json.dump(splits, f)

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(REPO, "configs", "dense_probe_2d_rex.yaml"))
    cfg.embeddings.root = os.path.join(tmp, "dense_emb")
    cfg.embeddings.models = ["toy"]
    cfg.groundtruth.root = os.path.join(tmp, "dense_gt")
    cfg.experiment.save_root = os.path.join(tmp, "out", "dense_probes")
    cfg.experiment.input_dim = EMB_DIM
    cfg.experiment.total_steps = 400
    cfg.experiment.eval_freq = 200
    cfg.experiment.learning_rates = [0.03]
    path = os.path.join(tmp, "dense_smoke.yaml")
    OmegaConf.save(cfg, path)

    run([sys.executable, "-m", "ctbench.dense.probe", "--config", path,
         "--models", "toy", "--probe-types", "cls", "patch"], env)
    for probe in ("cls", "patch"):
        metrics_path = os.path.join(tmp, "out", "dense_probes", "toy", probe,
                                    "best_metrics.json")
        assert os.path.exists(metrics_path), f"missing {metrics_path}"
        with open(metrics_path) as f:
            m = json.load(f)
        auroc = m.get("test_metrics", m).get("macro_auroc")
        assert auroc and auroc > 0.85, f"dense {probe} AUROC {auroc}"
        print(f"[dense/{probe}] OK — macro AUROC {auroc:.3f}")


def main():
    with tempfile.TemporaryDirectory(prefix="ctbench_smoke_") as tmp:
        env = dict(os.environ)
        env.update({
            "CTBENCH_DATA_ROOT": os.path.join(tmp, "data"),
            "CTBENCH_FEATURES_ROOT": os.path.join(tmp, "emb"),
            "CTBENCH_OUTPUT_ROOT": os.path.join(tmp, "out"),
            "PYTHONPATH": REPO,
        })
        volume_level(tmp, env)
        dense(tmp, env)
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
