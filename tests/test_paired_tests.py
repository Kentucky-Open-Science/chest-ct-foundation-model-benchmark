"""Unit tests for ctbench.paired_tests (CPU, synthetic data)."""
import csv
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ctbench import paired_tests as pt


def synthetic(n=200, c=4, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < 0.3).astype(np.float32)
    y[0], y[1] = 1, 0  # every class has a positive and a negative
    signal = y + noise * rng.standard_normal((n, c))
    return y, signal


def test_holm_matches_hand_computation():
    assert pt.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert pt.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_p_two_sided():
    assert pt.p_two_sided(np.ones(100)) == 0.0
    d = np.r_[np.ones(99), -1.0]
    assert pt.p_two_sided(d) == pytest.approx(0.02)
    assert pt.p_two_sided(np.r_[np.ones(50), -np.ones(50)]) == pytest.approx(1.0)


def test_resample_indices_are_the_run_benchmark_indices():
    idx = pt.resample_indices(50, 10, 2024)
    ref = np.random.default_rng(2024).integers(0, 50, size=(10, 50))
    assert np.array_equal(idx, ref)


def test_macro_matches_sklearn_and_flags_degenerate_classes():
    y, s = synthetic()
    auroc, auprc = pt.macro_auroc_auprc(y, s)
    assert auroc == pytest.approx(roc_auc_score(y, s, average="macro"))
    assert auprc == pytest.approx(average_precision_score(y, s, average="macro"))
    y2 = y.copy()
    y2[:, 2] = 0
    assert all(np.isnan(pt.macro_auroc_auprc(y2, s)))


def test_paired_bootstrap_detects_a_better_model_and_is_antisymmetric():
    y, good = synthetic(noise=0.5, seed=1)
    bad = y + 3.0 * np.random.default_rng(3).standard_normal(y.shape)
    runs = {"good": [(y, good)], "bad": [(y, bad)]}
    res = pt.paired_bootstrap(runs, [("good", "bad"), ("bad", "good")], seed=7, n_resamples=300)
    fwd, rev = res["deltas"]
    for k in pt.METRICS:
        assert fwd[k]["delta"] > 0 and fwd[k]["ci"][0] > 0 and fwd[k]["p_two_sided"] < 0.01
        assert rev[k]["delta"] == pytest.approx(-fwd[k]["delta"])
        assert rev[k]["ci"] == pytest.approx([-fwd[k]["ci"][1], -fwd[k]["ci"][0]])
        assert fwd[k]["n_resamples"] == 300


def test_per_model_interval_uses_shared_resamples_and_seed_mean():
    y, s1 = synthetic(seed=4)
    s2 = y + np.random.default_rng(6).standard_normal(y.shape)
    res = pt.paired_bootstrap({"m": [(y, s1), (y, s2)], "o": [(y, s1)]}, [("m", "o")], seed=11, n_resamples=200)
    idx = pt.resample_indices(len(y), 200, 11)
    est = np.mean([[pt.macro_auroc_auprc(y[i], s[i]) for i in idx] for s in (s1, s2)], axis=0)
    point = np.mean([pt.macro_auroc_auprc(y, s) for s in (s1, s2)], axis=0)
    got = res["per_model"]["m"]
    assert got["n_seeds"] == 2
    assert got["auroc"] == pytest.approx([point[0]] + list(np.percentile(est[:, 0], pt.CI)))
    assert got["auprc"] == pytest.approx([point[1]] + list(np.percentile(est[:, 1], pt.CI)))


def test_labels_must_match_across_models():
    y, s = synthetic()
    y2 = y.copy()
    y2[5] = 1 - y2[5]
    with pytest.raises(AssertionError):
        pt.paired_bootstrap({"a": [(y, s)], "b": [(y2, s)]}, [("a", "b")], seed=0, n_resamples=10)


def write_run(d, model, setting, seed, y, s, names):
    np.savez(d / f"{model}_{setting}_seed{seed}.npz", y_true=y, y_prob=s, y_pred=(s > 0.5).astype(int))
    (d / f"{model}_{setting}_seed{seed}.json").write_text(json.dumps({"test_volume_names": names}))


def test_run_families_and_csv(tmp_path):
    y, _ = synthetic(n=120, seed=8)
    names = [f"scan_{i}" for i in range(len(y))]
    rng = np.random.default_rng(9)
    for m, noise in (("a", 0.4), ("b", 1.0), ("c", 2.5)):
        for seed in (0, 1):
            write_run(tmp_path, m, "ctrate", seed, y, y + noise * rng.standard_normal(y.shape), names)
    cfg = {"n_resamples": 100, "ci_percentiles": [2.5, 97.5], "alpha": 0.05,
           "settings": {"ctrate": {"seed": 3, "estimand": "seed0"}},
           "planned": [["a", "b"], ["b", "c"]], "added": [["a", "c"]]}
    res = pt.run(cfg, str(tmp_path))
    rows = res["ctrate"]["deltas"]
    for k in pt.METRICS:
        ps = [r[k]["p_two_sided"] for r in rows[:2]]
        assert [r[k]["p_adjusted"] for r in rows[:2]] == pytest.approx(pt.holm(ps))
        assert rows[0][k]["adjustment"] == "holm_2"
        assert rows[2][k]["family"] == "added" and rows[2][k]["adjustment"] == "bonferroni_3"
        assert rows[2][k]["significant"] == (rows[2][k]["p_two_sided"] < 0.05 / 3)
    assert res["ctrate"]["per_model"]["a"]["n_seeds"] == 1  # seed0 estimand
    out = tmp_path / "paired.csv"
    pt.write_csv(res, out, {"a": "Model A"})
    with open(out, newline="") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 2 * 3
    assert table[0]["model_a"] == "Model A" and table[0]["metric"] == "auroc"
