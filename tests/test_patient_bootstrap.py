"""Unit tests for ctbench.dense.patient_bootstrap (CPU, synthetic data)."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ctbench.dense import patient_bootstrap as pb
from ctbench.paired_tests import holm, resample_indices


def synthetic_rows(n_patients=12, seed=0, n_classes=3):
    """Rows grouped by patient (1-3 scans of 20 rows each), integer scores with ties."""
    rng = np.random.default_rng(seed)
    patient = np.concatenate([np.full(20 * rng.integers(1, 4), p) for p in range(n_patients)])
    y = rng.random((len(patient), n_classes)) < 0.15
    scores = np.round(2 * y + rng.standard_normal(y.shape))  # few distinct values: ties
    return scores, y, patient


def test_weighted_kernel_equals_sklearn_on_rebuilt_resamples():
    scores, y, patient = synthetic_rows()
    n_pat = patient.max() + 1
    idx = resample_indices(n_pat, 25, 1)
    W = pb.patient_weights(idx, n_pat)
    for c in range(y.shape[1]):
        TP, ALL, _ = pb.prep_class(scores[:, c], y[:, c], patient, n_pat)
        ap, auc = pb.weighted_ap_auc(TP, ALL, W)
        for r in range(idx.shape[0]):
            rows = np.concatenate([np.nonzero(patient == p)[0] for p in idx[r]])
            yr, sr = y[rows, c], scores[rows, c]
            if yr.all() or not yr.any():
                assert np.isnan(ap[r]) and np.isnan(auc[r])
                continue
            assert ap[r] == pytest.approx(average_precision_score(yr, sr), abs=1e-12)
            assert auc[r] == pytest.approx(roc_auc_score(yr, sr), abs=1e-12)


def test_kernel_marks_a_resample_without_positives_undefined():
    scores = np.array([0.9, 0.1, 0.5, 0.4])
    y = np.array([True, False, False, False])
    patient = np.array([0, 0, 1, 1])
    TP, ALL, _ = pb.prep_class(scores, y, patient, 2)
    ap, auc = pb.weighted_ap_auc(TP, ALL, np.array([[1.0, 0.0], [1.0, 2.0]]))
    assert ap[0] == pytest.approx(1.0) and auc[0] == pytest.approx(1.0)
    assert np.isnan(ap[1]) and np.isnan(auc[1])


def test_valid_classes_counts_patients_not_rows():
    patient = np.repeat(np.arange(6), 10)
    y = np.zeros((60, 3), dtype=bool)
    y[:50, 0] = True                      # 5 positive patients, negatives present
    y[:40, 1] = True                      # 4 positive patients
    y[:, 2] = True                        # no negative row
    assert pb.valid_classes(y, patient, 5).tolist() == [True, False, False]


def test_summarize_drops_undefined_resamples_and_applies_holm():
    rng = np.random.default_rng(2)
    R, C = 400, 3
    base = rng.uniform(0.6, 0.8, (C, 1 + R))
    ap = {"u": base.copy(), "g": base + 0.05, "d": base + 0.05 + rng.normal(0, 0.02, (C, 1 + R))}
    auc = {m: v.copy() for m, v in ap.items()}
    for m in ap:                           # the same three resamples undefined for every model
        ap[m][1, [1, 2, 3]] = np.nan
        auc[m][1, [1, 2, 3]] = np.nan
    out = pb.summarize(ap, auc, ["c0", "c1", "c2"], family=[("g", "u"), ("d", "g")], per_class_pairs=[("g", "u")])
    assert out["per_model"]["u"]["n_resamples"] == R - 3
    assert out["per_model"]["u"]["auprc"][0] == pytest.approx(base[:, 0].mean())
    first, second = out["deltas"]
    assert first["auprc"]["delta"] == pytest.approx(0.05)
    assert first["auprc"]["n_resamples"] == R - 3
    assert first["auprc"]["p_two_sided"] == 0.0
    ps = [r["auroc"]["p_two_sided"] for r in out["deltas"]]
    assert [r["auroc"]["p_holm"] for r in out["deltas"]] == pytest.approx(holm(ps))
    pc = {r["class"]: r for r in out["per_class_deltas"]}
    assert pc["c1"]["auprc"]["n_resamples"] == R - 3 and pc["c0"]["auprc"]["n_resamples"] == R


def test_bootstrap_column_end_to_end(tmp_path):
    scores, y, patient = synthetic_rows(n_patients=15, seed=3, n_classes=4)
    y[:, 3] = False
    y[patient < 2, 3] = True               # class 3: two positive patients, not scored
    names = np.array(["a", "b", "c", "d"])
    rng = np.random.default_rng(4)
    pid = np.array([f"valid_{p}" for p in patient])
    for m, noise in (("m1", 0.5), ("m2", 2.0)):
        s = y + noise * rng.standard_normal(y.shape)
        np.savez(tmp_path / f"{m}.npz", scores=s, labels=y.astype(float), patient=pid, classes=names)
    data, classes = pb.load_scores(str(tmp_path), ["m1", "m2"])
    ap, auc, scored, patients = pb.bootstrap_column(data, classes, min_patients=5, n_resamples=50, seed=2024)
    assert scored.tolist() == ["a", "b", "c"]
    assert len(patients) == 15 and ap["m1"].shape == (3, 51)
    for c in range(3):  # column 0 is the full test set
        assert ap["m1"][c, 0] == pytest.approx(average_precision_score(y[:, c], data["m1"]["scores"][:, c]))
        assert auc["m2"][c, 0] == pytest.approx(roc_auc_score(y[:, c], data["m2"]["scores"][:, c]))
    out = pb.summarize(ap, auc, scored, family=[("m1", "m2")])
    assert out["deltas"][0]["auprc"]["delta"] > 0
    pb.write_tables([{"task": "rex", "probe": "patch", **out}], str(tmp_path / "res"), {"m1": "Model 1"})
    text = (tmp_path / "res" / "dense_probes_jmi.csv").read_text()
    assert "Model 1,rex,patch,3," in text
