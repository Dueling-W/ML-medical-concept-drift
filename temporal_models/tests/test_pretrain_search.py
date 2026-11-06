"""
Tests for pretrain_search.py: hand values for expand_grid, make_folds, score_config (with a fake
find_epochs) and summarize_scores; the real summer samples for the folds; a tiny model for the
end-to-end checks.

    python temporal_models/tests/test_pretrain_search.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402
import pretrain  # noqa: E402

TOY_SCALER = (20.0, 4.0)


def tiny_build(input_shape):
    """Small stand-in for the real builders, so the end-to-end tests run in seconds."""
    m = keras.Sequential([keras.Input(input_shape), keras.layers.LSTM(4), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse", metrics=["mae"])
    return m


def toy_samples(y, weekday, origin=None, horizon=7):
    """Samples dict with the given scaled y and origin weekday (0 = Monday); X is zero elsewhere."""
    n = len(y)
    X = np.zeros((n, 14, 9), dtype="float32")
    X[np.arange(n), -1, 1 + np.asarray(weekday)] = 1.0
    origin = np.arange(13, 13 + n) if origin is None else np.asarray(origin)
    return {"X": X, "y": np.asarray(y, dtype=float), "origin": origin, "target_day": origin + horizon}


def run_tests(mod, ds):
    """Runs every test against `mod` (pretrain_search, or a reference copy). Returns # failed."""
    results = {"PASS": 0, "FAIL": 0, "TODO": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except NotImplementedError:
            status, msg = "TODO", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    def close(got, want, what, tol=1e-4):
        assert abs(got - want) <= tol, f"{what}: got {got:.4f}, expected {want:.4f}"

    pre = data_io.pretrain_set(ds)
    n_pre = len(pre["y"])

    # ------------------------------------------------------------------ expand_grid
    def t_grid_hand():
        g = mod.expand_grid({"lr": [1e-2, 1e-3], "units": [16, 32, 64]})
        assert len(g) == 6, f"{len(g)} settings, expected 6"
        assert g[0] == {"lr": 0.01, "units": 16}, f"first {g[0]}"
        assert g[1] == {"lr": 0.01, "units": 32}, f"second {g[1]} (the last key should change fastest)"
        assert g[-1] == {"lr": 0.001, "units": 64}, f"last {g[-1]}"

    def t_grid_edges():
        assert mod.expand_grid({}) == [{}], f"empty grid gave {mod.expand_grid({})}, expected [{{}}]"
        assert mod.expand_grid({"dense": [False, True]}) == [{"dense": False}, {"dense": True}]
        n = len(mod.expand_grid(cfg.PRETRAIN_GRID))
        want = int(np.prod([len(v) for v in cfg.PRETRAIN_GRID.values()]))
        assert n == want, f"config grid gave {n} settings, expected {want}"

    def t_grid_separate():
        g = mod.expand_grid({"lr": [1e-2, 1e-3], "units": [16, 32]})
        g[0]["units"] = 999
        assert [s["units"] for s in g] == [999, 32, 16, 32], \
            f"changing one setting changed others: {g} (build a new dict per combination)"

    def t_grid_bare_value():
        try:
            mod.expand_grid({"model": "lstm", "lr": [1e-3]})
        except AssertionError:
            return
        raise AssertionError('{"model": "lstm"} (not a list) should raise AssertionError')

    # ------------------------------------------------------------------ make_folds
    def t_folds_hand():
        f = mod.make_folds(76, 3, 14, 7)
        assert len(f) == 3, f"{len(f)} folds"
        got = [(len(t), int(t[0]), int(t[-1]), int(v[0]), int(v[-1]), len(v)) for t, v in f]
        want = [(27, 0, 26, 34, 47, 14), (41, 0, 40, 48, 61, 14), (55, 0, 54, 62, 75, 14)]
        assert got == want, f"(n_train, first, last, val first, val last, n_val) {got}, expected {want}"

    def t_folds_match_split():
        tr, va = pretrain.split_pretrain(pre)
        for k in (1, 3):
            t, v = mod.make_folds(n_pre, k)[-1]
            assert np.array_equal(pre["origin"][t], tr["origin"]), f"{k} folds: last train differs from split_pretrain"
            assert np.array_equal(pre["origin"][v], va["origin"]), f"{k} folds: last val differs from split_pretrain"

    def t_folds_no_leak():
        for k, (t, v) in enumerate(mod.make_folds(n_pre, 3)):
            last_label, first_val = pre["target_day"][t].max(), pre["origin"][v].min()
            assert last_label < first_val, f"fold {k}: train label day {last_label} >= val origin {first_val}"
            assert v[0] - t[-1] - 1 == cfg.VAL_GAP, f"fold {k}: gap {v[0] - t[-1] - 1}, expected {cfg.VAL_GAP}"
        vals = np.concatenate([v for _, v in mod.make_folds(n_pre, 3)])
        assert np.array_equal(vals, np.arange(n_pre - 42, n_pre)), "val blocks should tile the last 42 samples in order"

    def t_folds_too_many():
        assert len(mod.make_folds(76, 4, 14, 7)) == 4, "4 folds still fit (fold 0 trains on 13)"
        try:
            mod.make_folds(76, 5, 14, 7)
        except AssertionError:
            return
        raise AssertionError("5 folds of 14 with gap 7 leave fold 0 no train samples: should raise")

    # ------------------------------------------------------------------ score_config, fake find_epochs
    def t_score_fake():
        calls = []

        def fake(build_fn, train, val, seed, **kw):
            calls.append((len(train["y"]), int(val["origin"][0]), seed, kw))
            return 3, {"val_loss": [1.0, 0.8, 0.5, 0.6, 0.7], "val_mae": [0.9, 0.7, 0.55, 0.5, 0.6]}

        folds = mod.make_folds(n_pre, 2)
        real = mod.find_epochs
        mod.find_epochs = fake
        try:
            rows = mod.score_config(tiny_build, pre, folds, [4, 7], TOY_SCALER, patience=5, batch_size=8)
        finally:
            mod.find_epochs = real
        assert len(rows) == 4, f"{len(rows)} rows, expected 2 folds x 2 seeds = 4"
        want_keys = {"fold", "seed", "n_train", "best_epoch", "epochs_run", "val_mae", "mean_mae", "weekday_mae"}
        assert want_keys <= set(rows[0]), f"missing keys {sorted(want_keys - set(rows[0]))}"
        assert [(r["fold"], r["seed"]) for r in rows] == [(0, 4), (0, 7), (1, 4), (1, 7)], \
            f"row order {[(r['fold'], r['seed']) for r in rows]}"
        close(rows[0]["val_mae"], 2.2, "val_mae (0.55 at best epoch 3, x SD 4)")
        assert rows[0]["best_epoch"] == 3 and rows[0]["epochs_run"] == 5, \
            f"best_epoch {rows[0]['best_epoch']}, epochs_run {rows[0]['epochs_run']}"
        assert [r["n_train"] for r in rows] == [41, 41, 55, 55], f"n_train {[r['n_train'] for r in rows]}"
        assert [c[:3] for c in calls] == [(41, 61, 4), (41, 61, 7), (55, 75, 4), (55, 75, 7)], \
            f"find_epochs got (n_train, first val origin, seed) {[c[:3] for c in calls]}"
        assert calls[0][3] == {"patience": 5, "batch_size": 8}, f"search_kw passed on as {calls[0][3]}"
        for r, (t, v) in zip(rows, [folds[0], folds[0], folds[1], folds[1]]):
            base = mod.baselines(pretrain.take(pre, t), pretrain.take(pre, v), TOY_SCALER)
            close(r["mean_mae"], base["mean_mae"], f"fold {r['fold']} mean_mae")
            close(r["weekday_mae"], base["weekday_mae"], f"fold {r['fold']} weekday_mae")

    # ------------------------------------------------------------------ score_config, real find_epochs
    def t_score_real():
        folds = mod.make_folds(n_pre, 2)
        short = {"max_epochs": 15, "patience": 3}
        rows = mod.score_config(tiny_build, pre, folds, [0], ds["scaler"], **short)
        t, v = folds[1]
        best, h = pretrain.find_epochs(tiny_build, pretrain.take(pre, t), pretrain.take(pre, v), 0, **short)
        assert rows[1]["best_epoch"] == best, f"best_epoch {rows[1]['best_epoch']}, direct run {best}"
        close(rows[1]["val_mae"], h["val_mae"][best - 1] * ds["scaler"][1], "val_mae vs a direct run", tol=1e-3)
        assert 1.5 < rows[1]["val_mae"] < 8, f"val_mae {rows[1]['val_mae']:.2f} counts: not in counts per day?"

    # ------------------------------------------------------------------ summarize_scores
    hand_rows = [dict(zip(("fold", "seed", "val_mae", "mean_mae", "weekday_mae", "best_epoch"), r))
                 for r in [(0, 0, 3.0, 3.2, 3.4, 2), (1, 0, 2.0, 3.0, 2.8, 4),
                           (0, 1, 3.4, 3.2, 3.4, 6), (1, 1, 2.4, 3.0, 2.8, 10)]]

    def t_summary_hand():
        s = mod.summarize_scores(hand_rows)
        close(s["val_mae"], 2.7, "val_mae")
        close(s["val_mae_sd"], 0.4 / np.sqrt(2), "val_mae_sd (SD of the per-seed means 2.5 and 2.9, ddof 1)")
        close(s["mean_mae"], 3.1, "mean_mae")
        close(s["weekday_mae"], 3.1, "weekday_mae")
        close(s["skill"], 2.7 / 3.1, "skill (ratio of the means, not the mean of the row ratios)")
        close(s["best_epoch"], 5.0, "best_epoch (median)")
        assert s["n"] == 4, f"n {s['n']}"

    def t_summary_one_seed():
        s = mod.summarize_scores([r for r in hand_rows if r["seed"] == 0])
        close(s["val_mae_sd"], 0.0, "val_mae_sd with one seed")
        close(s["val_mae"], 2.5, "val_mae")
        assert all(isinstance(s[k], float) for k in ("val_mae", "val_mae_sd", "skill", "best_epoch")), \
            f"types {[type(s[k]).__name__ for k in ('val_mae', 'val_mae_sd', 'skill', 'best_epoch')]}"

    # ------------------------------------------------------------------ given helpers
    def t_baselines_hand():
        # train: Mondays 0, 2 and Tuesdays 4 (mean 2); val: one Monday 1, one Tuesday 5
        train = toy_samples([0.0, 2.0, 4.0], [0, 0, 1])
        val = toy_samples([1.0, 5.0], [0, 1])
        b = mod.baselines(train, val, TOY_SCALER)
        close(b["mean_mae"], (1 + 3) / 2 * 4, "mean_mae (|1-2| and |5-2|, x SD 4)")
        close(b["weekday_mae"], (0 + 1) / 2 * 4, "weekday_mae (Monday mean 1, Tuesday mean 4)")
        # horizon 1: a Sunday origin targets Monday
        b1 = mod.baselines(toy_samples([0.0, 2.0, 4.0], [6, 6, 0], horizon=1),
                           toy_samples([1.0, 5.0], [6, 0], horizon=1), TOY_SCALER)
        close(b1["weekday_mae"], b["weekday_mae"], "weekday_mae with horizon 1")

    def t_split_setting():
        name, mc, lr, kw = mod.split_setting({})
        assert (name, lr) == ("lstm", cfg.PRETRAIN_LR) and mc == cfg.MODEL, "defaults"
        assert kw == {"patience": cfg.PRETRAIN_PATIENCE, "batch_size": cfg.PRETRAIN_BATCH,
                      "max_epochs": cfg.PRETRAIN_MAX_EPOCHS}, f"search_kw {kw}"
        before = dict(cfg.MODEL)
        name, mc, lr, kw = mod.split_setting({"model": "bilstm", "lr": 3e-3, "units": 16,
                                              "patience": 20, "batch": 8})
        assert (name, lr, mc["units"], kw["patience"], kw["batch_size"]) == ("bilstm", 3e-3, 16, 20, 8)
        assert cfg.MODEL == before, "split_setting changed cfg.MODEL"
        for bad in ({"unit": [16]}, {"model": "gru"}):
            try:
                mod.split_setting(bad)
            except AssertionError:
                continue
            raise AssertionError(f"{bad} should raise AssertionError")

    def t_run_search():
        settings = [{"units": 4, "max_epochs": 4, "patience": 2}, {"units": 8, "max_epochs": 4, "patience": 2}]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            table = mod.run_search(settings, pre, mod.make_folds(n_pre, 1), [0], ds["scaler"], out,
                                   log=lambda *_: None)
            rows = pd.read_csv(out / "rows.csv")
            assert (out / "summary.csv").exists(), "no summary.csv"
        assert len(table) == 2 and len(rows) == 2, f"summary {len(table)} rows, rows.csv {len(rows)}"
        assert table["val_mae"].is_monotonic_increasing, "summary not sorted by val_mae"
        assert {"p_units", "p_max_epochs", "setting_id", "skill"} <= set(table.columns), f"columns {list(table.columns)}"
        assert (rows["epochs_run"] <= 4).all(), f"max_epochs not passed on: {rows['epochs_run'].tolist()}"

    for name, fn in [
        ("expand_grid: hand values (2 x 3, last key fastest)", t_grid_hand),
        ("expand_grid: empty grid, one key, the config grid", t_grid_edges),
        ("expand_grid: every setting is its own dict", t_grid_separate),
        ("expand_grid: a bare value (not a list) raises", t_grid_bare_value),
        ("make_folds: hand values (76, 3 folds, val 14, gap 7)", t_folds_hand),
        ("make_folds: last fold = split_pretrain (1 and 3 folds)", t_folds_match_split),
        ("make_folds: train labels end before each val block", t_folds_no_leak),
        ("make_folds: too many folds raises", t_folds_too_many),
        ("score_config: fake find_epochs (val MAE at best epoch, counts)", t_score_fake),
        ("score_config: matches a direct find_epochs run", t_score_real),
        ("summarize_scores: hand values", t_summary_hand),
        ("summarize_scores: one seed, plain floats", t_summary_one_seed),
        ("baselines (given): hand values, horizon 1", t_baselines_hand),
        ("split_setting (given): defaults, overrides, bad keys", t_split_setting),
        ("run_search (given): 2 settings, files written, sorted", t_run_search),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":
    import pretrain_search

    sys.exit(run_tests(pretrain_search, data_io.load_dataset()))
