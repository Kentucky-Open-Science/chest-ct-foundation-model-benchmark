"""Unit test for ctbench.export_results (synthetic run_benchmark outputs)."""
import csv
import json

from ctbench import export_results as ex

CLASSES = ["Cardiomegaly", "Emphysema"]


def agg(arm, n_seeds, value):
    metric = {k: {"mean": value, "std": 0.01} for k in ex.METRICS}
    return {"n_seeds": n_seeds,
            "seed_mean_std": {"macro": metric,
                              "per_class": {c: {"auroc": {"mean": value + i / 10}} for i, c in enumerate(CLASSES)}},
            "bootstrap_ci_mean_across_seeds": {"macro": {k: [value - 0.02, value + 0.02] for k in ex.METRICS}}}


def test_export_adds_then_replaces(tmp_path):
    a, p, r = tmp_path / "aggregate", tmp_path / "per_run", tmp_path / "results"
    for d in (a, p, r):
        d.mkdir()
    for arm in ex.MACRO:
        (a / f"m_{arm}.json").write_text(json.dumps(agg(arm, 5, 0.7)))
    seed0 = {"seed": 0, "macro": {k: 0.71234 for k in ex.METRICS},
             "bootstrap": {"macro": {k: [0.7, 0.73] for k in ex.METRICS}},
             "per_class": {c: {"auroc": 0.5} for c in CLASSES}}
    (p / "m_ctrate_seed0.json").write_text(json.dumps(seed0))

    log = ex.export(str(a), str(p), [("m", "Model M")], str(r))
    assert "ctrate_indomain: add Model M" in log
    with open(r / "ctrate_indomain.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["model"] == "Model M" and row["n_seeds"] == "5"
    assert row["auroc"] == "0.7123" and row["auroc_ci95"] == "0.7000-0.7300"
    with open(r / "rad_frozen.csv", newline="") as f:
        assert next(csv.DictReader(f))["auprc"] == "0.7"
    with open(r / "ctrate_per_class_seed_mean.csv", newline="") as f:
        assert [x["Model M"] for x in csv.DictReader(f)] == ["0.7", "0.8"]
    with open(r / "ctrate_per_class.csv", newline="") as f:
        assert [x["Model M"] for x in csv.DictReader(f)] == ["0.5", "0.5"]

    # A second export with the same inputs changes nothing.
    assert ex.export(str(a), str(p), [("m", "Model M")], str(r), check=True) == []
