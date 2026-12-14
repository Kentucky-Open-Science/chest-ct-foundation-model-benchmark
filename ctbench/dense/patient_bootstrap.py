"""
Patient-level paired bootstrap for dense (slice- and patch-level) probes.

A dense probe scores many rows (slices or patch tokens) per scan, and the rows of
one patient are not independent, so the bootstrap resamples test patients: all
scans and rows of a drawn patient enter together, with multiplicity. The same
resamples are used for every model, so differences between models are paired.

  - Resamples: ``np.random.default_rng(seed).integers(0, n_patients, (n_resamples, n_patients))``
    (seed 2024 and 2,000 resamples in the paper), over the sorted patient ids.
  - Statistic: macro AUROC and macro AUPRC over the scored classes. A class is
    scored when the test rows hold at least ``min_patients`` distinct positive
    patients and at least one negative row, for every model (each model may have
    its own label grid). A row is positive for a class when its label is above zero.
  - Per-class AP and ROC AUC of a resample are exact: scikit-learn's definitions
    with every row weighted by its patient's multiplicity, so one sort per class
    and model serves all resamples.
  - A resample in which a scored class has no positive or no negative row has no
    defined macro average. It is left out of that model's interval and of every
    test involving that model (the counts are reported).
  - Interval: 2.5th and 97.5th percentiles. p (two-sided): twice the smaller
    tail, as in ``ctbench.paired_tests``. Holm over the comparisons listed as the
    ``family`` of a column, separately per metric.

Per-row test scores go in one file per model, ``<scores_dir>/<model>.npz`` with
``scores`` [rows, classes] (logits or probabilities), ``labels`` [rows, classes]
(binary presence or fractional coverage), ``patient`` [rows] (patient id per row)
and ``classes`` [classes] (class names, the same order in every file).

    # score a column from per-row test scores (and keep the per-class distributions)
    python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \\
        --column rex_patch --scores <scores_dir> --save-dist rex_patch_dist.npz --out-json rex_patch.json
    # summarize saved per-class distributions without rescoring
    python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \\
        --column rex_patch --from-dist rex_patch_dist.npz --out-json rex_patch.json
    # write the results CSVs from one or more column summaries
    python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \\
        --tables rex_cls.json rex_patch.json totalseg_cls.json totalseg_patch.json --out-dir results
"""
import argparse
import csv
import json
import os

import numpy as np
import scipy.sparse as sp

from ctbench.paired_tests import CI, N_RESAMPLES, delta_summary, holm, percentile_ci, resample_indices

METRICS = ("auroc", "auprc")


def valid_classes(y_pos, patient, min_patients=5):
    """Boolean mask of classes with >= min_patients positive patients and >= 1 negative row."""
    out = np.zeros(y_pos.shape[1], dtype=bool)
    for c in range(y_pos.shape[1]):
        col = y_pos[:, c]
        out[c] = bool((~col).any()) and len(np.unique(patient[col])) >= min_patients
    return out


def patient_weights(idx, n_patients):
    """[n_patients, n_resamples] multiplicity of every patient in every resample."""
    return np.stack([np.bincount(i, minlength=n_patients) for i in idx], axis=1).astype(np.float64)


# --------------------------------------------------------------------------- #
# Exact AP / ROC AUC of one class under integer patient weights
# --------------------------------------------------------------------------- #
# scikit-learn puts one threshold at every distinct score. With tps_k / all_k the
# cumulative positive / total counts at the end of distinct-score group k
# (descending score):
#     AP  = sum_k (tps_k - tps_{k-1}) / tps_K * tps_k / all_k
#     AUC = sum_k (fps_k - fps_{k-1}) * (tps_k + tps_{k-1}) / 2 / (tps_K * fps_K)
# A resample is the same rows weighted by their patient's multiplicity, so counts
# become weighted counts. Groups with no positive (other than the one just before
# a positive group, and the last group) can be merged into the next kept group
# without changing either sum; the kept groups' counts per patient go in sparse
# matrices, and a resample's increments are (matrix @ weights).

def prep_class(scores, y, patient, n_patients):
    """Sort once. Returns (TP, ALL, n_groups): CSR [kept groups, n_patients] counts
    of positive / all rows per kept score interval and patient."""
    n = scores.shape[0]
    if not np.isfinite(scores).all():
        raise ValueError("non-finite score")
    order = np.argsort(-scores, kind="stable")
    s, ys, ps = scores[order], y[order], patient[order].astype(np.int64)
    new = np.empty(n, dtype=bool)
    new[0] = True
    np.not_equal(s[1:], s[:-1], out=new[1:])
    gid = np.cumsum(new, dtype=np.int64) - 1
    n_groups = int(gid[-1]) + 1
    pos_g = np.zeros(n_groups, dtype=bool)
    pos_g[gid[ys]] = True
    keep = pos_g.copy()
    keep[:-1] |= pos_g[1:]
    keep[-1] = True
    kid = (np.cumsum(keep, dtype=np.int64) - keep)[gid]
    k = int(keep.sum())
    ALL = sp.coo_matrix((np.ones(n), (kid, ps)), shape=(k, n_patients)).tocsr()
    TP = sp.coo_matrix((np.ones(int(ys.sum())), (kid[ys], ps[ys])), shape=(k, n_patients)).tocsr()
    return TP, ALL, n_groups


def weighted_ap_auc(TP, ALL, W, max_elems=3e7):
    """AP and ROC AUC for every column of W ([n_patients, R]). NaN where the class
    has no positive or no negative row in that resample."""
    k, r_total = TP.shape[0], W.shape[1]
    step = int(max(1, min(r_total, max_elems // max(k, 1))))
    ap, auc = np.empty(r_total), np.empty(r_total)
    for r0 in range(0, r_total, step):
        Wc = np.ascontiguousarray(W[:, r0:r0 + step], dtype=np.float64)
        dtp = np.asarray(TP @ Wc)
        dal = np.asarray(ALL @ Wc)
        tp = np.cumsum(dtp, axis=0)
        al = np.cumsum(dal, axis=0)
        n_p = tp[-1].copy()
        n_n = al[-1] - n_p
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = tp / al
            prec[~(al > 0)] = 0.0
            a = (dtp * prec).sum(0) / n_p
            u = ((dal - dtp) * (tp - 0.5 * dtp)).sum(0) / (n_p * n_n)
        bad = (n_p <= 0) | (n_n <= 0)
        a[bad] = np.nan
        u[bad] = np.nan
        ap[r0:r0 + step], auc[r0:r0 + step] = a, u
    return ap, auc


def class_distributions(scores, y_pos, patient, n_patients, W):
    """Per-class AP and AUC under every weight column: two [classes, R] arrays."""
    ap = np.empty((scores.shape[1], W.shape[1]))
    auc = np.empty_like(ap)
    for c in range(scores.shape[1]):
        TP, ALL, _ = prep_class(np.ascontiguousarray(scores[:, c]), np.ascontiguousarray(y_pos[:, c]),
                                patient, n_patients)
        ap[c], auc[c] = weighted_ap_auc(TP, ALL, W)
    return ap, auc


# --------------------------------------------------------------------------- #
# Summary of per-class distributions
# --------------------------------------------------------------------------- #
def summarize(ap, auc, classes, family=(), per_class_pairs=(), ci=CI):
    """Macro intervals, paired differences and Holm-corrected tests.

    ap, auc: {model: [classes, 1 + R]}; column 0 is the full test set, columns
             1.. the resamples; NaN where the class is undefined in a resample.
    family:  [(a, b), ...] Holm-corrected together, per metric.
    per_class_pairs: [(a, b), ...] with a per-class difference and interval.
    """
    dist = {"auroc": auc, "auprc": ap}
    models = list(ap)
    bad = {m: (np.isnan(ap[m][:, 1:]) | np.isnan(auc[m][:, 1:])).any(0) for m in models}
    point = {k: {m: float(v[m][:, 0].mean()) for m in models} for k, v in dist.items()}
    est = {k: {m: np.where(bad[m], np.nan, v[m][:, 1:].mean(0)) for m in models} for k, v in dist.items()}

    per_model = {}
    for m in models:
        e = {"n_resamples": int((~bad[m]).sum()), "undefined_resamples": int(bad[m].sum())}
        for k in METRICS:
            e[k] = [point[k][m]] + percentile_ci(est[k][m][~bad[m]], ci)
        per_model[m] = e

    deltas = []
    for a, b in family:
        row = {"a": a, "b": b}
        for k in METRICS:
            row[k] = delta_summary(est[k][a], est[k][b], point[k][a] - point[k][b], ci)
        deltas.append(row)
    for k in METRICS:
        for r, p in zip(deltas, holm([r[k]["p_two_sided"] for r in deltas])):
            r[k]["p_holm"] = p
            r[k]["holm_family_size"] = len(deltas)

    per_class = []
    for a, b in per_class_pairs:
        for i, c in enumerate(classes):
            row = {"a": a, "b": b, "class": str(c)}
            for k, v in dist.items():
                da, db = v[a][i, 1:], v[b][i, 1:]
                row[k] = delta_summary(da, db, v[a][i, 0] - v[b][i, 0], ci)
                row[k].pop("p_two_sided")
            per_class.append(row)
    return {"classes": [str(c) for c in classes], "n_classes": len(classes), "per_model": per_model,
            "deltas": deltas, "per_class_deltas": per_class}


# --------------------------------------------------------------------------- #
# Scoring a column from per-row test scores
# --------------------------------------------------------------------------- #
def load_scores(scores_dir, models):
    out = {}
    for m in models:
        with np.load(os.path.join(scores_dir, f"{m}.npz"), allow_pickle=False) as z:
            out[m] = {k: z[k] for k in ("scores", "labels", "patient", "classes")}
    classes = out[models[0]]["classes"]
    for m in models:
        assert np.array_equal(out[m]["classes"], classes), f"{m}: class order differs"
    return out, classes


def bootstrap_column(data, classes, min_patients=5, n_resamples=N_RESAMPLES, seed=2024):
    """Per-class distributions of every model on shared patient resamples.

    data: {model: {"scores", "labels", "patient"}}. Returns (ap, auc, scored classes,
    patient ids); ap/auc as summarize() takes them.
    """
    models = list(data)
    patients = np.unique(data[models[0]]["patient"])
    for m in models:
        assert np.array_equal(np.unique(data[m]["patient"]), patients), f"{m}: test patients differ"
    scored = np.ones(len(classes), dtype=bool)
    for m in models:
        scored &= valid_classes(data[m]["labels"] > 0, data[m]["patient"], min_patients)
    idx = resample_indices(len(patients), n_resamples, seed)
    W = np.concatenate([np.ones((len(patients), 1)), patient_weights(idx, len(patients))], axis=1)
    ap, auc = {}, {}
    for m in models:
        pid = np.searchsorted(patients, data[m]["patient"])
        ap[m], auc[m] = class_distributions(data[m]["scores"][:, scored], data[m]["labels"][:, scored] > 0,
                                            pid, len(patients), W)
    return ap, auc, np.asarray(classes)[scored], patients


# --------------------------------------------------------------------------- #
# Results tables
# --------------------------------------------------------------------------- #
def write_tables(summaries, out_dir, names=None, prefix="dense_probes_jmi"):
    """<prefix>.csv (per model and column) and <prefix>_paired.csv (differences)."""
    names = names or {}
    n = lambda m: names.get(m, m)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{prefix}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "probe", "n_classes", "auroc", "auroc_ci95", "auprc", "auprc_ci95",
                    "n_resamples"])
        for s in summaries:
            for m, e in s["per_model"].items():
                w.writerow([n(m), s["task"], s["probe"], s["n_classes"]]
                           + [x for k in METRICS for x in (f"{e[k][0]:.4f}", f"{e[k][1]:.4f}-{e[k][2]:.4f}")]
                           + [e["n_resamples"]])
    with open(os.path.join(out_dir, f"{prefix}_paired.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "probe", "class", "metric", "model_a", "model_b", "delta", "ci_low", "ci_high",
                    "p_two_sided", "p_holm", "n_resamples"])
        for s in summaries:
            for k in METRICS:
                for r in s["deltas"]:
                    e = r[k]
                    w.writerow([s["task"], s["probe"], "macro", k, n(r["a"]), n(r["b"]), f"{e['delta']:.4f}",
                                f"{e['ci'][0]:.4f}", f"{e['ci'][1]:.4f}", f"{e['p_two_sided']:.3f}",
                                f"{e['p_holm']:.3f}", e["n_resamples"]])
            for k in METRICS:
                for r in s["per_class_deltas"]:
                    e = r[k]
                    w.writerow([s["task"], s["probe"], r["class"], k, n(r["a"]), n(r["b"]), f"{e['delta']:.4f}",
                                f"{e['ci'][0]:.4f}", f"{e['ci'][1]:.4f}", "", "", e["n_resamples"]])


def main():
    from omegaconf import OmegaConf

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="configs/dense_bootstrap.yaml")
    ap.add_argument("--column", help="column of the config, e.g. rex_patch")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", help="directory of per-row test scores, <model>.npz")
    src.add_argument("--from-dist", help="per-class distributions saved by --save-dist")
    src.add_argument("--tables", nargs="+", help="column summaries (--out-json files) to write as CSV")
    ap.add_argument("--save-dist")
    ap.add_argument("--out-json")
    ap.add_argument("--out-dir", help="with --tables: where the CSVs go")
    a = ap.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(a.config), resolve=True)

    if a.tables:
        summaries = [json.load(open(p)) for p in a.tables]
        write_tables(summaries, a.out_dir or ".", cfg.get("display_names"))
        return
    if not (a.column and a.out_json):
        ap.error("--column and --out-json are required with --scores or --from-dist")
    col = cfg["columns"][a.column]
    models = list(cfg["models"])
    if a.scores:
        data, classes = load_scores(a.scores, models)
        ap_d, auc_d, classes, patients = bootstrap_column(data, classes, int(cfg["min_patients"]),
                                                          int(cfg["n_resamples"]), int(cfg["seed"]))
        if a.save_dist:
            np.savez_compressed(a.save_dist, models=np.array(models), classes=classes,
                                ap=np.stack([ap_d[m] for m in models]), auc=np.stack([auc_d[m] for m in models]))
        n_patients = len(patients)
    else:
        with np.load(a.from_dist) as z:
            have = [str(m) for m in z["models"]]
            ap_d = {m: z["ap"][have.index(m)] for m in models}
            auc_d = {m: z["auc"][have.index(m)] for m in models}
            classes = z["classes"]
        n_patients = None
    out = summarize(ap_d, auc_d, classes, [tuple(p) for p in cfg.get("family", [])],
                    [tuple(p) for p in col.get("per_class_pairs", [])], tuple(cfg["ci_percentiles"]))
    out = {"column": a.column, "task": col["task"], "probe": col["probe"], "n_patients": n_patients,
           "settings": {k: cfg[k] for k in ("n_resamples", "seed", "ci_percentiles", "min_patients")}, **out}
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=1)
    for m, e in out["per_model"].items():
        print(f"{m:>18s}  " + "  ".join(f"{k.upper()} {e[k][0]:.4f} [{e[k][1]:.4f}, {e[k][2]:.4f}]" for k in METRICS)
              + f"  resamples {e['n_resamples']}")
    for r in out["deltas"]:
        print(f"  {r['a']} - {r['b']}: " + "  ".join(
            f"{k.upper()} {r[k]['delta']:+.4f} [{r[k]['ci'][0]:+.4f}, {r[k]['ci'][1]:+.4f}] "
            f"p={r[k]['p_two_sided']:.3f} holm={r[k]['p_holm']:.3f}" for k in METRICS))


if __name__ == "__main__":
    main()
