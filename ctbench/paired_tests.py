"""
Paired bootstrap tests between models scored on the same test scans.

Every model is scored on the same bootstrap resamples of the test set, so the
difference between two models is computed resample by resample and its interval
reflects only how the two models differ on identical scans.

  - Resamples: ``np.random.default_rng(seed).integers(0, n_test, (n_resamples, n_test))``,
    the indices ``run_benchmark`` uses for its confidence intervals (seed 2024 for
    CT-RATE, 2025 for both RAD-ChestCT settings; 2,000 resamples).
  - Statistic: macro AUROC and macro AUPRC over the label set. The estimand of a
    model is probe seed 0 (``seed0``) or the mean over its available probe seeds
    (``seed_mean``), computed within each resample.
  - Interval: the 2.5th and 97.5th percentiles of the resampled differences.
  - p-value (two-sided): ``min(1, 2 * min(F, 1 - F))`` with F the fraction of
    resampled differences at or below zero; its resolution is 2 / n_resamples
    (0.001 for 2,000 resamples), and a value of 0 means p < 0.001.
  - Planned comparisons are Holm-corrected together within each setting and
    metric. Comparisons added after the planned results were seen are judged
    against a Bonferroni threshold, alpha / (planned + added).
  - A resample in which some class has no positive or no negative scan has no
    macro AUROC; such resamples are left out of the intervals and tests (the
    count is reported). None occurred in the published results.

Inputs are the per-run files written by ``python -m ctbench.run_benchmark``
(``<per_run>/<model>_<setting>_seed<s>.npz`` with ``y_true`` and ``y_prob``, and
the matching ``.json`` with ``test_volume_names``).

    python -m ctbench.paired_tests --config configs/paired_tests.yaml \\
        --out-json $CTBENCH_OUTPUT_ROOT/paired_tests.json --out-csv results/paired_tests.csv
"""
import argparse
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

N_RESAMPLES = 2000
CI = (2.5, 97.5)
METRICS = ("auroc", "auprc")


# --------------------------------------------------------------------------- #
# Statistics shared with ctbench.dense.patient_bootstrap
# --------------------------------------------------------------------------- #
def resample_indices(n, n_resamples=N_RESAMPLES, seed=0):
    """(n_resamples, n) index matrix; identical for every model given (n, seed)."""
    return np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))


def percentile_ci(x, ci=CI):
    lo, hi = np.percentile(x, ci)
    return [float(lo), float(hi)]


def p_two_sided(d):
    """Two-sided bootstrap p-value: twice the smaller tail, F = fraction of d <= 0.

    This is the paper's definition (twice the smaller of the fractions of resampled
    differences at or below zero and above zero; resolution 2/n_resamples, 0.001 for
    2,000). It assumes continuous differences: identical models (every difference 0)
    give p = 0.
    """
    f = float(np.mean(np.asarray(d) <= 0))
    return float(min(1.0, 2 * min(f, 1 - f)))


def holm(ps):
    """Holm step-down adjusted p-values, returned in input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def delta_summary(da, db, point_delta, ci=CI):
    """Interval and p-value of a - b over the resamples where both are defined."""
    d = np.asarray(da) - np.asarray(db)
    ok = np.isfinite(d)
    d = d[ok]
    lo, hi = percentile_ci(d, ci)
    return {"delta": float(point_delta), "ci": [lo, hi], "p_two_sided": p_two_sided(d),
            "ci_excludes_zero": bool(lo > 0 or hi < 0), "n_resamples": int(ok.sum())}


# --------------------------------------------------------------------------- #
# Scan-level macro metrics
# --------------------------------------------------------------------------- #
def macro_auroc_auprc(y_true, y_prob):
    """(macro AUROC, macro AUPRC); (nan, nan) if a class lacks a positive or a negative."""
    y = np.asarray(y_true) > 0.5
    if (~y.any(0)).any() or y.all(0).any():
        return float("nan"), float("nan")
    return (float(roc_auc_score(y, y_prob, average="macro")),
            float(average_precision_score(y, y_prob, average="macro")))


def resample_scores(y_true, y_prob, idx):
    """[n_resamples, 2] array of (macro AUROC, macro AUPRC), one row per resample."""
    return np.array([macro_auroc_auprc(y_true[i], y_prob[i]) for i in idx])


def _resample_job(args):
    key, y_true, y_prob, n_resamples, seed = args
    idx = resample_indices(y_true.shape[0], n_resamples, seed)
    return key, resample_scores(y_true, y_prob, idx)


def paired_bootstrap(runs, pairs, seed, n_resamples=N_RESAMPLES, ci=CI, workers=1):
    """Paired bootstrap of macro AUROC / AUPRC.

    runs:  {model: [(y_true, y_prob), ...]}, one entry per probe seed of the
           estimand (the estimand is the mean over the entries). Every model must
           be scored on the same scans in the same order.
    pairs: [(a, b), ...]; each delta is a - b.
    Returns {"per_model": {...}, "deltas": [...]}.
    """
    ref = next(iter(runs.values()))[0][0]
    jobs = []
    for m, rs in runs.items():
        assert rs, f"{m}: no runs"
        for s, (y_true, y_prob) in enumerate(rs):
            assert np.array_equal(y_true, ref), f"{m}: test labels differ from the other models"
            assert y_prob.shape == y_true.shape, f"{m}: score shape {y_prob.shape} != {y_true.shape}"
            jobs.append(((m, s), y_true, y_prob, n_resamples, seed))
    dist = {}
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_resample_job, jobs))
    else:
        results = [_resample_job(j) for j in jobs]
    for (m, _), d in results:
        dist.setdefault(m, []).append(d)
    # Estimand per resample: mean over the model's seeds.
    est = {m: np.mean(ds, axis=0) for m, ds in dist.items()}
    point = {m: np.mean([macro_auroc_auprc(yt, yp) for yt, yp in runs[m]], axis=0) for m in runs}

    per_model = {}
    for m in runs:
        ok = np.isfinite(est[m]).all(1)
        e = {"n_seeds": len(runs[m]), "undefined_resamples": int((~ok).sum())}
        for j, k in enumerate(METRICS):
            e[k] = [float(point[m][j])] + percentile_ci(est[m][ok, j], ci)
        per_model[m] = e

    deltas = []
    for a, b in pairs:
        row = {"a": a, "b": b}
        for j, k in enumerate(METRICS):
            row[k] = delta_summary(est[a][:, j], est[b][:, j], point[a][j] - point[b][j], ci)
        deltas.append(row)
    return {"per_model": per_model, "deltas": deltas}


# --------------------------------------------------------------------------- #
# Inputs and the configured families of comparisons
# --------------------------------------------------------------------------- #
def load_runs(per_run_dir, model, setting, estimand):
    """[(y_true, y_prob), ...] and the test volume names, for the seeds of the estimand."""
    paths = glob.glob(os.path.join(per_run_dir, f"{model}_{setting}_seed*.npz"))
    seeds = sorted(int(p.rsplit("seed", 1)[1].split(".")[0]) for p in paths)
    if estimand == "seed0":
        seeds = [s for s in seeds if s == 0]
    elif estimand != "seed_mean":
        raise ValueError(f"unknown estimand {estimand!r} (seed0 or seed_mean)")
    if not seeds:
        raise FileNotFoundError(f"no per-run results for {model} {setting} in {per_run_dir}")
    runs, names = [], None
    for s in seeds:
        z = np.load(os.path.join(per_run_dir, f"{model}_{setting}_seed{s}.npz"))
        with open(os.path.join(per_run_dir, f"{model}_{setting}_seed{s}.json")) as f:
            vols = json.load(f)["test_volume_names"]
        assert names is None or vols == names, f"{model} seed{s} {setting}: test order differs"
        names = vols
        runs.append((z["y_true"], z["y_prob"]))
    return runs, names


def run(cfg, per_run_dir, workers=1):
    """All configured settings: planned pairs (Holm) and added pairs (Bonferroni)."""
    planned = [tuple(p) for p in cfg["planned"]]
    added = [tuple(p) for p in cfg.get("added", [])]
    alpha = float(cfg.get("alpha", 0.05))
    n_all = len(planned) + len(added)
    out = {"settings": {"n_resamples": int(cfg["n_resamples"]), "ci_percentiles": list(cfg["ci_percentiles"]),
                        "alpha": alpha, "n_planned": len(planned), "n_added": len(added),
                        "setting": {k: dict(v) for k, v in cfg["settings"].items()}}}
    for setting, scfg in cfg["settings"].items():
        models = sorted({m for p in planned + added for m in p})
        runs, ref_names = {}, None
        for m in models:
            runs[m], names = load_runs(per_run_dir, m, setting, scfg["estimand"])
            assert ref_names is None or names == ref_names, f"{m} {setting}: test scans differ"
            ref_names = names
        res = paired_bootstrap(runs, planned + added, int(scfg["seed"]), int(cfg["n_resamples"]),
                               tuple(cfg["ci_percentiles"]), workers)
        rows_p, rows_a = res["deltas"][:len(planned)], res["deltas"][len(planned):]
        for k in METRICS:
            for r, p in zip(rows_p, holm([r[k]["p_two_sided"] for r in rows_p])):
                r[k].update(family="planned", p_adjusted=p, adjustment=f"holm_{len(rows_p)}",
                            significant=bool(p < alpha))
            for r in rows_a:
                p = r[k]["p_two_sided"]
                r[k].update(family="added", p_adjusted=min(1.0, p * n_all), adjustment=f"bonferroni_{n_all}",
                            significant=bool(p < alpha / n_all))
        out[setting] = {"n_test": len(ref_names), "per_model": res["per_model"], "deltas": res["deltas"]}
    return out


def write_csv(results, path, names=None):
    """One row per setting x metric x comparison."""
    names = names or {}
    cols = ["setting", "metric", "model_a", "model_b", "family", "delta", "ci_low", "ci_high",
            "p_two_sided", "p_adjusted", "adjustment", "significant"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for setting in results["settings"]["setting"]:
            for k in METRICS:
                for r in results[setting]["deltas"]:
                    e = r[k]
                    w.writerow([setting, k, names.get(r["a"], r["a"]), names.get(r["b"], r["b"]), e["family"],
                                f"{e['delta']:.4f}", f"{e['ci'][0]:.4f}", f"{e['ci'][1]:.4f}",
                                f"{e['p_two_sided']:.3f}", f"{e['p_adjusted']:.3f}", e["adjustment"],
                                str(e["significant"]).lower()])


def main():
    from omegaconf import OmegaConf

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="configs/paired_tests.yaml")
    ap.add_argument("--per-run", help="per-run directory (default: per_run_dir of the config)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(a.config), resolve=True)
    res = run(cfg, a.per_run or cfg["per_run_dir"], a.workers)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    if a.out_csv:
        write_csv(res, a.out_csv, cfg.get("display_names"))
    for setting in cfg["settings"]:
        print(f"[{setting}] n_test={res[setting]['n_test']}")
        for r in res[setting]["deltas"]:
            print("  " + f"{r['a']} - {r['b']}: " + "  ".join(
                f"{k.upper()} {r[k]['delta']:+.4f} [{r[k]['ci'][0]:+.4f}, {r[k]['ci'][1]:+.4f}] "
                f"p={r[k]['p_two_sided']:.3f} adj={r[k]['p_adjusted']:.3f}{' *' if r[k]['significant'] else ''}"
                for k in METRICS))


if __name__ == "__main__":
    main()
