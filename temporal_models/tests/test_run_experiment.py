"""
Tests for run_experiment.py and results_io.py: a real checkpoint run (lstm, seed 0, every condition
+ matched budget) into a temporary folder, then checks on what it wrote (exactly the aggregated
files, nothing else) and on reading it back. About 30 s on the GPU.

    python temporal_models/tests/test_run_experiment.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import results_io  # noqa: E402
import run_experiment  # noqa: E402

CONDS = ["static", "monthly", "constant", "triggered", "matched_budget"]


def run_tests(tmp):
    results = {"PASS": 0, "FAIL": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    out = run_experiment.main(["--checkpoint", "--matched-budget", "--out", str(tmp), "--tag", "a"])
    logs = {r["condition"]: r["logs"] for r in results_io.read_run(out)}

    def t_files():
        want = ["config.json"] + results_io.FILES
        missing = [w for w in want if not (out / w).exists()]
        assert not missing, f"missing {missing}"
        written = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
        assert written == sorted(want), f"extra files: {sorted(set(written) - set(want))}"

    def t_config():
        c = json.loads((out / "config.json").read_text())
        assert c["grid"] == {"models": ["lstm"], "seeds": [0], "conditions": CONDS[:4], "matched_budget": True}, c["grid"]
        assert c["settings"]["WINDOW_N"] == 42 and "EPISODE" in c["settings"] and c["run"]["started"]

    def t_matched_budget():
        n_trig = int(logs["triggered"]["updates"]["trained"].sum())
        n_mb = int(logs["matched_budget"]["updates"]["trained"].sum())
        asked = len(logs["matched_budget"]["updates"])
        assert asked == n_trig, f"matched budget asked for {asked} updates, triggered trained {n_trig}"
        assert n_mb <= n_trig, f"matched budget trained {n_mb} > {n_trig}"

    def t_start_equal():
        first = [logs[c]["daily"]["forecast"].iloc[0] for c in CONDS]
        assert np.ptp(first) < 1e-4, f"day-89 forecasts differ: {first}"

    def t_summary():
        s = pd.read_csv(out / "results.csv")
        assert s.condition.tolist() == CONDS and (s.seed == 0).all(), s[["condition", "seed"]]
        mae = {c: logs[c]["daily"]["abs_error"].mean() for c in CONDS}
        assert np.allclose(s.set_index("condition").loc[CONDS, "mae"], [mae[c] for c in CONDS]), "results MAE != logs"
        tgt = json.loads((run_experiment.cfg.DATASET_DIR / "metadata.json").read_text()).get("target", {"first": 7, "last": 7})
        days = tgt["last"] - tgt["first"] + 1
        assert np.allclose(s["mae_per_day"] * days, s["mae"]), f"MAE per day should be MAE / {days}"
        assert len(pd.read_csv(out / "monthly.csv")) == 5 * 10, "monthly.csv rows (5 conditions x 10)"
        md = (out / "summary.md").read_text()
        assert "Triggered − matched budget" in md and "Drift alarms" in md, "summary.md sections"

    def t_reproducible():
        out_b = run_experiment.main(["--checkpoint", "--out", str(tmp), "--tag", "b"])
        for c in CONDS[:4]:
            a = logs[c]["daily"]["forecast"].to_numpy()
            b = {r["condition"]: r["logs"] for r in results_io.read_run(out_b)}[c]["daily"]["forecast"].to_numpy()
            assert np.allclose(a, b, atol=1e-3), f"{c}: rerun differs by up to {np.abs(a - b).max():.4f}"

    def t_check_runs_catches():
        bad = {c: {k: v.copy() for k, v in logs[c].items()} for c in ("static", "monthly")}
        bad["monthly"]["daily"].loc[0, "forecast"] += 1
        try:
            run_experiment.check_runs(bad, "lstm", 0)
        except AssertionError:
            pass
        else:
            raise AssertionError("check_runs missed conditions that start from different forecasts")
        bad = {c: {k: v.copy() for k, v in logs[c].items()} for c in ("static", "monthly")}
        bad["static"]["updates"] = logs["monthly"]["updates"]
        try:
            run_experiment.check_runs(bad, "lstm", 0)
        except AssertionError:
            return
        raise AssertionError("check_runs missed a static run that fine-tuned")

    for name, fn in [
        ("every output file written", t_files),
        ("config.json holds the grid, settings and run info", t_config),
        ("matched budget asks for the triggered run's update count", t_matched_budget),
        ("all conditions start from the same forecast", t_start_equal),
        ("summary and monthly tables match the logs", t_summary),
        ("a rerun with the same seed reproduces the forecasts", t_reproducible),
        ("sabotage: check_runs catches unequal starts and a training static run", t_check_runs_catches),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed")
    return results["FAIL"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        sys.exit(run_tests(Path(d)))
