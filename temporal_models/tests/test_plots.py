"""
Tests for plots.py: every figure is written from synthetic logs on the real calendar (one seed and
several seeds), and monthly_mae_frame averages over seeds. Look at the PNGs themselves by eye.

    python temporal_models/tests/test_plots.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402
import metrics  # noqa: E402
import stream  # noqa: E402


def fake_logs(ds, condition, seed):
    rng = np.random.default_rng(seed)
    st = ds["stream"]
    fc = st["y_raw"] + rng.normal(0, 3, len(st["y_raw"]))
    daily = pd.DataFrame({"t": st["origin"], "target_day": st["target_day"], "forecast": fc,
                          "actual": st["y_raw"], "abs_error": np.abs(fc - st["y_raw"]), "monitor": 10.0,
                          "alarm": False, "state": "", "updated": False})
    days = {"static": [], "monthly": [96, 126, 157], "constant": list(range(89, 357)), "triggered": [227, 234, 241]}[condition]
    upd = pd.DataFrame({"t": days, "trained": True, "n_window": 42, "first_origin": 0, "last_origin": 0,
                        "loss": 0.1, "seconds": 0.05}, columns=stream.UPDATE_COLUMNS)
    al = pd.DataFrame({"t": [227], "ks_d": [0.5], "ks_p": [0.001]})
    return {"daily": daily, "updates": upd, "alarms": al}


def run_tests(mod, ds, out):
    results = {"PASS": 0, "FAIL": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    conds = ["static", "monthly", "constant", "triggered"]
    runs = [{"model": "lstm", "condition": c, "seed": s, "logs": fake_logs(ds, c, s)} for c in conds for s in (0, 1)]

    def written(p):
        assert p.exists() and p.stat().st_size > 10_000, f"{p.name} missing or empty"

    def t_fva():
        p = mod.forecast_vs_actual({c: fake_logs(ds, c, 0) for c in conds}, ds, out / "fva.png", title="toy")
        written(Path(p))

    def t_fva_subset():
        written(Path(mod.forecast_vs_actual({"static": fake_logs(ds, "static", 0)}, ds, out / "fva1.png")))

    def t_monthly_frame():
        f = mod.monthly_mae_frame(runs, ds)
        assert list(f.index) == conds and len(f.columns) == 9, f.shape
        a = metrics.monthly_table(runs[0]["logs"]["daily"], ds).set_index("month")["mae"]
        b = metrics.monthly_table(runs[1]["logs"]["daily"], ds).set_index("month")["mae"]
        assert np.isclose(f.loc["static", "12"], (a["12"] + b["12"]) / 2), "not the mean over seeds"

    def t_monthly_png():
        written(Path(mod.monthly_mae(runs, ds, out / "mmae.png")))

    def t_cost():
        _, summ = metrics.summarize(runs, ds)
        written(Path(mod.cost_vs_accuracy(summ, out / "cva.png")))
        _, summ1 = metrics.summarize([r for r in runs if r["seed"] == 0], ds)
        written(Path(mod.cost_vs_accuracy(summ1, out / "cva1.png")))       # one seed: no error bars

    def t_fixed_colours():
        assert list(mod.COLORS)[:4] == conds, "condition colours out of the fixed order"
        assert len(set(mod.COLORS.values())) == len(mod.COLORS), "two conditions share a colour"

    for name, fn in [
        ("forecast_vs_actual: four panels written", t_fva),
        ("forecast_vs_actual: a single condition works", t_fva_subset),
        ("monthly_mae_frame: conditions x 9 months, mean over seeds", t_monthly_frame),
        ("monthly_mae: written", t_monthly_png),
        ("cost_vs_accuracy: written with 2 seeds and with 1", t_cost),
        ("colours: fixed order, one per condition", t_fixed_colours),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed")
    return results["FAIL"]


if __name__ == "__main__":  # hand values are for the t+7 v2 dataset
    import plots

    keep = len(sys.argv) > 1                       # pass a folder to keep the PNGs and look at them
    out = Path(sys.argv[1]) if keep else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    sys.exit(run_tests(plots, data_io.load_dataset(cfg.DATASET_ROOTS["v2"] / "all"), out))
