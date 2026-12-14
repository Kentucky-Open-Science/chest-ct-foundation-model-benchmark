"""
Write a model's volume-level results into the CSV tables under results/.

Reads the outputs of ``python -m ctbench.run_benchmark`` (``aggregate/<model>_<arm>.json``
and ``per_run/<model>_ctrate_seed0.json``) and adds or replaces the model's row or
column in each table:

  ctrate_indomain.csv              probe seed 0 (the validation-selected probe) with its
                                   bootstrap CI; n_seeds counts the variance runs
  rad_frozen.csv, rad_retrained.csv
                                   mean over probe seeds, bootstrap CI of that mean
  ctrate_per_class.csv             per-class AUROC, probe seed 0
  ctrate_per_class_seed_mean.csv   per-class AUROC, mean over probe seeds
  rad_{frozen,retrained}_per_class.csv
                                   per-class AUROC, mean over probe seeds

    python -m ctbench.export_results --aggregate $CTBENCH_OUTPUT_ROOT/error_bars/aggregate \\
        --per-run $CTBENCH_OUTPUT_ROOT/error_bars/per_run --models dale_ct_d2=DALE-CT-D2

With --check nothing is written; every value that would change is listed.
"""
import argparse
import csv
import json
import os

METRICS = ["auprc", "auroc", "f1", "ba"]
MACRO = {"ctrate": "ctrate_indomain", "rad_frozen": "rad_frozen", "rad_retrained": "rad_retrained"}
PER_CLASS = [("ctrate", "seed0", "ctrate_per_class"), ("ctrate", "mean", "ctrate_per_class_seed_mean"),
             ("rad_frozen", "mean", "rad_frozen_per_class"), ("rad_retrained", "mean", "rad_retrained_per_class")]


def fmt(x):
    return str(round(float(x), 4))


def macro_row(agg, seed0, name):
    if seed0 is not None:  # CT-RATE: the seed-0 probe and its own interval
        val, ci = seed0["macro"], seed0["bootstrap"]["macro"]
    else:
        val = {k: agg["seed_mean_std"]["macro"][k]["mean"] for k in METRICS}
        ci = agg["bootstrap_ci_mean_across_seeds"]["macro"]
    row = {"model": name, "n_seeds": str(agg["n_seeds"])}
    for k in METRICS:
        row[k] = fmt(val[k])
        row[f"{k}_ci95"] = f"{ci[k][0]:.4f}-{ci[k][1]:.4f}"
    return row


def per_class_values(agg, seed0, which):
    if which == "seed0":
        return {c.lower(): v["auroc"] for c, v in seed0["per_class"].items()}
    return {c.lower(): v["auroc"]["mean"] for c, v in agg["seed_mean_std"]["per_class"].items()}


def read(path):
    if not os.path.exists(path):
        return None, []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def changes(old, new, keys, label):
    return [f"{label} {k}: {old.get(k)} -> {new[k]}" for k in keys if old.get(k) != new[k]]


def export(aggregate, per_run, models, results_dir, check=False):
    """Add or replace each model's rows and columns. Returns the list of changes."""
    log = []
    for key, name in models:
        agg = {arm: json.load(open(os.path.join(aggregate, f"{key}_{arm}.json"))) for arm in MACRO}
        seed0 = json.load(open(os.path.join(per_run, f"{key}_ctrate_seed0.json")))
        assert seed0["seed"] == 0, key
        for arm, table in MACRO.items():
            path = os.path.join(results_dir, f"{table}.csv")
            fields, rows = read(path)
            fields = fields or ["model", "n_seeds"] + [x for k in METRICS for x in (k, f"{k}_ci95")]
            new = macro_row(agg[arm], seed0 if arm == "ctrate" else None, name)
            hit = [r for r in rows if r["model"] == name]
            if hit:
                log += changes(hit[0], new, fields, f"{table} {name}")
                hit[0].update(new)
            else:
                log.append(f"{table}: add {name}")
                rows.append(new)
            if not check:
                write(path, fields, rows)
        for arm, which, table in PER_CLASS:
            path = os.path.join(results_dir, f"{table}.csv")
            fields, rows = read(path)
            vals = per_class_values(agg[arm], seed0, which)
            if not rows:
                classes = (list(seed0["per_class"]) if which == "seed0"
                           else list(agg[arm]["seed_mean_std"]["per_class"]))
                fields, rows = ["class"], [{"class": c} for c in classes]
            if name not in fields:
                log.append(f"{table}: add {name}")
                fields = fields + [name]
            for r in rows:
                v = fmt(vals[r["class"].lower()])
                if r.get(name) not in (None, v):
                    log.append(f"{table} {name} {r['class']}: {r[name]} -> {v}")
                r[name] = v
            if not check:
                write(path, fields, rows)
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--aggregate", required=True)
    ap.add_argument("--per-run", required=True)
    ap.add_argument("--models", nargs="+", required=True, metavar="KEY=NAME")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models]
    for line in export(a.aggregate, a.per_run, models, a.results_dir, a.check):
        print(line)


if __name__ == "__main__":
    main()
