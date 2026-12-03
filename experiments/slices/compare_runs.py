"""
Slice-pilot runs that differ in one setting (e.g. sdf.alpha), compared on the
same test cases.

First checks that the runs' config.json differ only in the --vary keys (and
in slices.points / base_stride, which only choose cached slices), and that
each method's recorded learner settings agree; any other difference is
printed as a warning, since the comparison would then not isolate the varied
setting.

Then, per method, label and metric, over the test cases every run scored
(each case's mean over its inputs; "all" is the mean over its labels):
the mean of each run, a Friedman test across all runs (does the setting
matter at all?), and each run against the --reference run: mean difference
with a 95% bootstrap interval and a paired Wilcoxon test, Holm-corrected
over all those pairwise tests. Ceiling rows come from each run's "ceiling"
point.

Usage:
  python -m experiments.slices.compare_runs \\
      --runs 1=results/slices/alpha1 3=results/slices/alpha3 5=results/slices/alpha5 \\
             7=results/slices/alpha7 10=results/slices/alpha10 \\
      --reference 5 [--vary sdf.alpha] [--point cases1_stride1] [--methods ...] [--out results/alpha_sweep]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare

from experiments.slices.compare_2d_3d import case_values, compare_values
from utils.results_io import read_rows, write_csv
from utils.stats import holm_adjust

METRICS = ("native_dice", "native_nsd", "dice", "nsd")
# Only choose which cached slices are used; runs may differ in them.
FREE = ("slices.points", "slices.base_stride")


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def setting_differences(configs: dict, vary: list) -> dict:
    """{dotted key: {run: value}} for keys that differ between the runs'
    configs, except vary and FREE (and keys below them)."""
    flat = {name: flatten(c) for name, c in configs.items()}
    keys = sorted(set().union(*flat.values()))
    skip = tuple(vary) + FREE
    differ = {}
    for key in keys:
        if any(key == s or key.startswith(f"{s}.") for s in skip):
            continue
        values = {name: f.get(key, "<absent>") for name, f in flat.items()}
        if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
            differ[key] = values
    return differ


def method_rows(rows: list, method: str, point: str) -> list:
    return [r for r in rows if r["method"] == method and (method == "ceiling" or r["point"] == point)]


def friedman(columns: list) -> float:
    """Friedman p over paired columns (runs); NaN when it cannot be computed."""
    if len(columns) < 3 or len(columns[0]) < 2:
        return float("nan")
    if all(np.allclose(c, columns[0]) for c in columns[1:]):
        return 1.0
    return float(friedmanchisquare(*columns).pvalue)


def sweep(results: dict, reference: str, methods: list, metrics: list, point: str) -> tuple:
    """(table rows, pairwise rows). results: {run name: rows}, in display order."""
    names = list(results)
    table, pairwise = [], []
    for method in methods:
        for metric in metrics:
            values = {n: case_values(method_rows(results[n], method, point), metric) for n in names}
            labels = sorted(set.intersection(*({k[1] for k in v} for v in values.values())),
                            key=lambda l: (l != "all", l))
            for label in labels:
                keys = sorted(set.intersection(*({k for k in v if k[1] == label} for v in values.values())))
                cols = [np.array([values[n][k] for k in keys]) for n in names]
                table.append({"method": method, "metric": metric, "label": label, "n": len(keys),
                              **{f"mean_{n}": float(c.mean()) for n, c in zip(names, cols)},
                              "friedman_p": friedman(cols)})
            for n in names:
                if n == reference:
                    continue
                stats, _ = compare_values({metric: values[n]}, {metric: values[reference]})
                pairwise += [{"method": method, "run": n, "reference": reference, **s} for s in stats]
    for row, p in zip(table, holm_adjust([r["friedman_p"] for r in table])):
        row["friedman_p_holm"] = p
    for row, p in zip(pairwise, holm_adjust([r["p"] for r in pairwise])):
        row["p_holm"] = p
    return table, pairwise


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="name=out_dir, in display order")
    parser.add_argument("--reference", required=True, help="Run name the others are compared with")
    parser.add_argument("--vary", nargs="+", default=["sdf.alpha"], help="config.json keys meant to differ")
    parser.add_argument("--point", default="cases1_stride1")
    parser.add_argument("--methods", nargs="+", default=None, help="Default: every method all runs have")
    parser.add_argument("--metrics", nargs="+", default=["native_dice", "native_nsd"], choices=METRICS)
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    parser.add_argument("--out", default=None, help="Prefix for <out>_table.csv and <out>_pairwise.csv")
    args = parser.parse_args()

    dirs = dict(spec.split("=", 1) for spec in args.runs)
    if args.reference not in dirs:
        raise SystemExit(f"--reference {args.reference!r} is not one of the runs {list(dirs)}.")

    # Do the runs differ only in what is meant to vary?
    configs = {n: json.loads((Path(d) / "config.json").read_text()) for n, d in dirs.items()}
    print("varied: " + "; ".join(f"{k} = " + ", ".join(f"{n}: {flatten(c).get(k, '<absent>')}"
                                                       for n, c in configs.items()) for k in args.vary))
    differ = setting_differences(configs, args.vary)
    for key, values in differ.items():
        print(f"WARNING: runs also differ in {key}: {values}")
    floats = ("dice", "nsd", "native_dice", "native_nsd")
    results = {n: read_rows([Path(d) / "results.csv"], (), floats) for n, d in dirs.items()}
    common = set.intersection(*({r["method"] for r in rows} for rows in results.values()))
    methods = args.methods or [m for m in ("floor", "position_only", "hypernet", "transformer_nocontext",
                                           "transformer", "ceiling") if m in common]
    for method in methods:
        recorded = {}
        for n, d in dirs.items():
            path = Path(d) / "learner_settings.json"
            if path.exists():
                recorded[n] = json.loads(path.read_text()).get(f"{args.point}/{method}")
        recorded = {n: s for n, s in recorded.items() if s is not None}
        if len({json.dumps(s, sort_keys=True) for s in recorded.values()}) > 1:
            print(f"WARNING: {method} was trained with different settings: {recorded}")
        missing = [n for n in dirs if n not in recorded and method != "ceiling"]
        if missing:
            print(f"note: no recorded {method} settings for runs {missing}")
    if differ:
        print("The runs differ in more than the varied setting: differences below are not attributable to it.")

    table, pairwise = sweep(results, args.reference, methods, args.metrics, args.point)
    names = list(dirs)
    width = 17
    for metric in args.metrics:
        rows = [r for r in table if r["metric"] == metric]
        n_cases = sorted({r["n"] for r in rows})
        print(f"\n==== {metric}: mean over {'/'.join(map(str, n_cases))} test cases; (diff vs {args.reference}, "
              f"* Holm p < {args.alpha}) ====")
        print(f"  {'method':<22}{'label':<11}" + "".join(f"{n + (' (ref)' if n == args.reference else ''):>{width}}"
                                                     for n in names) + f"{'Friedman p':>12}")
        for r in rows:
            cells = []
            for n in names:
                mean = r[f"mean_{n}"]
                if n == args.reference:
                    cells.append(f"{mean:.4f}")
                    continue
                pw = next(p for p in pairwise if p["method"] == r["method"] and p["run"] == n
                          and p["metric"] == metric and p["label"] == r["label"])
                star = "*" if not math.isnan(pw["p_holm"]) and pw["p_holm"] < args.alpha else " "
                cells.append(f"{mean:.4f} ({pw['mean_diff']:+.3f}{star})")
            print(f"  {r['method']:<22}{r['label']:<11}" + "".join(f"{c:>{width}}" for c in cells)
                  + f"{r['friedman_p_holm']:>12.3g}")
    print("\nFriedman p is Holm-adjusted over every (method, metric, label) row; pairwise p over every "
          "pairwise test. Single training seed: these cover variation between test cases, not between runs.")

    if args.out:
        write_csv(Path(f"{args.out}_table.csv"), table)
        write_csv(Path(f"{args.out}_pairwise.csv"), pairwise)
        print(f"Wrote {args.out}_table.csv and {args.out}_pairwise.csv")


if __name__ == "__main__":
    main()
