import json
import math
import subprocess
import sys

import numpy as np

from experiments.slices.compare_runs import friedman, setting_differences, sweep
from utils.results_io import RowWriter

FIELDS = ["point", "method", "case_id", "input", "task", "modality", "label",
          "dice", "nsd", "native_dice", "native_nsd"]


def _rows(shift, n=10, method="transformer", point="cases1_stride1"):
    rng = np.random.default_rng(0)                         # the same case effects in every run
    base = rng.normal(0.8, 0.05, n)
    return [{"point": point, "method": method, "case_id": f"c{i}", "input": f"c{i}/MRI", "task": "T",
             "modality": "MRI", "label": label, **{m: base[i] + shift + 0.001 * j for m in FIELDS[7:]}}
            for i in range(n) for j, label in enumerate(("A", "B"))]


def test_only_unexpected_setting_differences_are_reported():
    a = {"sdf": {"alpha": 5, "eikonal_lambda": 0.1}, "slices": {"points": [[1, 2]], "decoder_steps": 1000}}
    b = {"sdf": {"alpha": 1, "eikonal_lambda": 0.1}, "slices": {"points": [[1, 1]], "decoder_steps": 1000}}
    c = {"sdf": {"alpha": 3, "eikonal_lambda": 0.2}, "slices": {"points": [[1, 1]], "decoder_steps": 1000}}
    assert setting_differences({"5": a, "1": b}, ["sdf.alpha"]) == {}
    assert list(setting_differences({"5": a, "3": c}, ["sdf.alpha"])) == ["sdf.eikonal_lambda"]


def test_sweep_finds_a_consistent_shift_and_ignores_none():
    results = {"1": _rows(-0.05), "5": _rows(0.0), "10": _rows(0.0)}
    table, pairwise = sweep(results, "5", ["transformer"], ["dice"], "cases1_stride1")
    overall = next(r for r in table if r["label"] == "all")
    assert overall["n"] == 10 and math.isclose(overall["mean_1"] - overall["mean_5"], -0.05)
    assert overall["friedman_p"] < 0.01
    one = next(p for p in pairwise if p["run"] == "1" and p["label"] == "all")
    ten = next(p for p in pairwise if p["run"] == "10" and p["label"] == "all")
    assert one["p_holm"] < 0.05 and one["wins_3d"] == 10 and ten["mean_diff"] == 0 and ten["p"] == 1
    assert math.isnan(friedman([np.ones(5), np.ones(5)]))


def test_cli_warns_when_runs_differ_in_more_than_alpha(tmp_path):
    specs = []
    for name, shift, extra in (("1", -0.02, 0.1), ("5", 0.0, 0.1), ("10", 0.01, 0.2)):
        d = tmp_path / f"alpha{name}"
        d.mkdir()
        RowWriter(d / "results.csv", FIELDS, False).write(_rows(shift) + _rows(0.1, method="ceiling",
                                                                                point="ceiling"))
        (d / "config.json").write_text(json.dumps({"sdf": {"alpha": float(name), "eikonal_lambda": extra}}))
        specs.append(f"{name}={d}")
    out = subprocess.run([sys.executable, "-m", "experiments.slices.compare_runs", "--runs", *specs,
                          "--reference", "5", "--metrics", "native_dice", "--out", str(tmp_path / "s")],
                         capture_output=True, text=True, check=True).stdout
    assert "WARNING: runs also differ in sdf.eikonal_lambda" in out and "sdf.alpha = 1: 1.0" in out
    assert "transformer" in out and "ceiling" in out and (tmp_path / "s_pairwise.csv").exists()
