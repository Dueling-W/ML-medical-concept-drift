"""
Tests for stream.py: select_window on the real data, fine_tune on a tiny model, and run_stream on
a toy stream (the design's "steps up halfway" series) with the real calendar and label rule.

    python temporal_models/tests/test_stream.py
"""
import sys
from pathlib import Path

import numpy as np
import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402
import drift  # noqa: E402
from pretrain import take  # noqa: E402

STEP_DAY = 220            # toy series steps up on Jan 3 (slot 220)


def toy_step_dataset(ds, low=20.0, high=32.0, seed=0):
    """
    The real dataset with channel 0 and y replaced by a Poisson series that steps from `low` to
    `high` on STEP_DAY. Origins, weekdays, label rule and calendar stay real. The toy X holds the
    full count of each day (no partial as-of counts), so the step shows in the monitor at once.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(364)
    counts = rng.poisson(np.where(days < STEP_DAY, low, high)).astype(float)
    toy = {k: v for k, v in ds.items() if k not in ("pretrain", "stream", "pool")}
    L = ds["pretrain"]["X"].shape[1]
    for split in ("pretrain", "stream"):
        s = {k: v.copy() for k, v in ds[split].items()}
        for i, o in enumerate(s["origin"]):
            s["X"][i, :, 0] = data_io.from_counts(counts[o - L + 1:o + 1], ds["scaler"])
        s["y_raw"] = counts[s["target_day"]]
        s["y"] = data_io.from_counts(s["y_raw"], ds["scaler"])
        toy[split] = s
    toy["pool"] = {k: np.concatenate([toy["pretrain"][k], toy["stream"][k]]) for k in toy["stream"]}
    return toy


def tiny_model(pre, seed=0, epochs=40):
    """Small LSTM pre-trained on the given summer samples (stands in for a saved model)."""
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input(pre["X"].shape[1:]), keras.layers.LSTM(8), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse", metrics=["mae"])
    m.fit(pre["X"], pre["y"], epochs=epochs, batch_size=16, verbose=0)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])   # fresh optimizer
    return m


def copy_model(m):
    c = keras.models.clone_model(m)
    c.set_weights(m.get_weights())
    c.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return c


def run_tests(mod, ds):
    """Runs every test against `mod` (stream, or a reference copy). Returns # failed."""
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

    def eq(got, want, what):
        assert got == want, f"{what}: got {got}, expected {want}"

    pool = ds["pool"]
    span = lambda w: (len(w["origin"]), int(w["origin"][0]), int(w["origin"][-1]))
    toy = toy_step_dataset(ds)
    base = tiny_model(toy["pretrain"])
    cache = {}

    def stream(name, policy, epochs=3, **kw):
        """run_stream once per setting on the toy data; later tests reuse the logs."""
        if name not in cache:
            det, _ = drift.make_detector(toy, seed=0)
            model = copy_model(base)
            logs = mod.run_stream(model, toy, policy, det, epochs=epochs, **kw)
            cache[name] = (logs, model)
        return cache[name]

    # ---- select_window
    def t_window_hand():
        # hand values for dataset v2 (label usable 14 days after origin; first stream label day 103)
        eq(span(mod.select_window(pool, 89, 42)), (42, 47, 88), "t=89 (n, first, last origin)")
        eq(span(mod.select_window(pool, 103, 42)), (42, 48, 89), "t=103")
        eq(span(mod.select_window(pool, 200, 42)), (42, 145, 186), "t=200")
        eq(span(mod.select_window(pool, 89, 100)), (76, 13, 88), "t=89, n=100")

    def t_window_never_unlabelled():
        for t in ds["stream"]["origin"]:
            w = mod.select_window(pool, int(t), 42)
            assert (w["label_day"] <= t).all(), f"day {t}: window holds a label not known yet"
            assert (np.diff(w["origin"]) > 0).all(), f"day {t}: window not sorted by origin"
            assert len(w["origin"]) == min(42, int((pool["label_day"] <= t).sum())), f"day {t}: wrong size"

    def t_window_keys():
        w = mod.select_window(pool, 200, 42)
        assert set(w) == set(pool), f"keys {sorted(w)}"
        i = np.flatnonzero(pool["origin"] == 150)[0]
        j = np.flatnonzero(w["origin"] == 150)[0]
        assert np.array_equal(w["X"][j], pool["X"][i]) and w["y"][j] == pool["y"][i], "rows misaligned"

    # ---- fine_tune
    def t_fine_tune():
        m = copy_model(base)
        w = take(toy["pool"], np.arange(30, 72))
        before = [x.copy() for x in m.get_weights()]
        it0 = int(keras.ops.convert_to_numpy(m.optimizer.iterations))
        loss, sec = mod.fine_tune(m, w, 5)
        it1 = int(keras.ops.convert_to_numpy(m.optimizer.iterations))
        eq(it1 - it0, 5, "optimizer steps for 5 epochs (one batch = the whole window)")
        assert isinstance(loss, float) and np.isfinite(loss), f"loss {loss!r}, expected a finite float"
        assert sec > 0, f"seconds {sec}"
        assert any(not np.array_equal(a, b) for a, b in zip(before, m.get_weights())), "weights unchanged"

    # ---- run_stream
    def t_daily_shape():
        logs, _ = stream("static", drift.StaticPolicy())
        d = logs["daily"]
        eq(list(d.columns), mod.DAILY_COLUMNS, "daily columns")
        eq((len(d), int(d.t.iloc[0]), int(d.t.iloc[-1])), (268, 89, 356), "daily rows (n, first t, last t)")
        assert np.allclose(d.actual, toy["stream"]["y_raw"]), "actual is not y_raw"
        assert np.allclose(d.abs_error, (d.forecast - d.actual).abs()), "abs_error != |forecast - actual|"
        eq(list(logs["updates"].columns), mod.UPDATE_COLUMNS, "updates columns")
        eq(list(logs["alarms"].columns), mod.ALARM_COLUMNS, "alarms columns")

    def t_static():
        logs, model = stream("static", drift.StaticPolicy())
        eq(len(logs["updates"]), 0, "static update rows")
        assert all(np.array_equal(a, b) for a, b in zip(base.get_weights(), model.get_weights())), \
            "static changed the model"
        want = data_io.to_counts(base.predict(toy["stream"]["X"], verbose=0)[:, 0], ds["scaler"])
        assert np.allclose(logs["daily"].forecast, want, atol=1e-3), "static forecasts are not the base model's, in counts"

    def t_prequential():
        logs, _ = stream("constant", drift.ConstantPolicy(89, 1))
        first = logs["daily"].forecast.iloc[0]
        want = data_io.to_counts(base.predict(toy["stream"]["X"][:1], verbose=0)[0, 0], ds["scaler"])
        assert np.isclose(first, want, atol=1e-3), \
            f"day 89 forecast {first:.3f}, untrained model gives {want:.3f}: forecast before training"

    def t_constant_skips():
        logs, _ = stream("constant", drift.ConstantPolicy(89, 1))
        u = logs["updates"]
        eq((len(u), int(u.trained.sum()), int((~u.trained).sum())), (268, 255, 13), "update rows, trained, skipped")
        skipped = u.loc[~u.trained, "t"].tolist()
        eq((skipped[0], skipped[-1]), (90, 102), "first and last skipped day")
        assert u.loc[~u.trained, "loss"].isna().all() and (u.loc[~u.trained, "seconds"] == 0).all(), \
            "skipped rows should have loss NaN and seconds 0"
        eq(int(logs["daily"].updated.sum()), 255, "daily 'updated' count (trained days only)")

    def t_no_skip():
        logs, _ = stream("constant_noskip", drift.ConstantPolicy(89, 1), epochs=1, skip_unchanged=False)
        eq(int(logs["updates"].trained.sum()), 268, "trained updates with skip_unchanged=False")

    def t_windows_labelled():
        logs, _ = stream("constant", drift.ConstantPolicy(89, 1))
        u = logs["updates"]
        wait = int(ds["stream"]["label_available"][0] - ds["stream"]["origin"][0])     # 14 under the current weekly target
        bad = u[(u.last_origin >= 89) & (u.last_origin + wait > u.t)]
        assert bad.empty, f"windows with an unlabelled sample on days {bad.t.tolist()[:5]}"
        eq(int(u.n_window.min()), 42, "smallest window")

    def t_triggered_after_step():
        delay = cfg.EPISODE["delay"]
        logs, _ = stream("triggered", drift.TriggeredPolicy(7, 3, 14, delay=delay))
        al = logs["alarms"].t.tolist()
        assert al, "no alarm on a +12 count step"
        assert STEP_DAY <= al[0] <= STEP_DAY + 30, f"first alarm on day {al[0]}, step on {STEP_DAY}"
        u = logs["updates"]
        eq(u.t.tolist()[:3], [al[0] + delay, al[0] + delay + 7, al[0] + delay + 14],
           "first episode's update days")
        eq(logs["daily"].alarm.sum(), len(al), "daily alarm flags vs alarm log rows")

    def t_triggered_delay():
        logs, _ = stream("triggered_delay30", drift.TriggeredPolicy(7, 3, 14, delay=30))
        al = logs["alarms"].t.tolist()
        u = logs["updates"]
        eq(u.t.tolist()[:3], [al[0] + 30, al[0] + 37, al[0] + 44], "update days with delay 30")
        post = lambda df: [int((df.last_origin.iloc[i] + 7) - max(df.first_origin.iloc[i] + 7, STEP_DAY) + 1)
                           for i in range(min(3, len(df)))]
        configured_delay = stream("triggered", drift.TriggeredPolicy(7, 3, 14, delay=cfg.EPISODE["delay"]))[0]["updates"]
        assert sum(post(u)) > sum(post(configured_delay)), \
            f"post-step labels per update: delay 30 {post(u)}, configured delay {post(configured_delay)}"

    def t_alarms_same_across_policies():
        a = stream("static", drift.StaticPolicy())[0]["alarms"].t.tolist()
        b = stream("triggered", drift.TriggeredPolicy(7, 3, 14, delay=cfg.EPISODE["delay"]))[0]["alarms"].t.tolist()
        eq(a, b, "alarm days, static vs triggered (asof monitor does not depend on the model)")

    def t_static_error_rises():
        d = stream("static", drift.StaticPolicy())[0]["daily"]
        before = d[d.target_day < STEP_DAY].abs_error.mean()
        after = d[d.target_day >= STEP_DAY].abs_error.mean()
        assert after > 1.5 * before, f"static MAE {before:.1f} before the step, {after:.1f} after"

    def t_constant_adapts():
        s = stream("static", drift.StaticPolicy())[0]["daily"]
        c = stream("constant", drift.ConstantPolicy(89, 1))[0]["daily"]
        late = lambda d: d[d.target_day >= STEP_DAY + 60].abs_error.mean()
        assert late(c) < late(s), f"constant MAE {late(c):.1f} vs static {late(s):.1f}, 60+ days after the step"

    for name, fn in [
        ("select_window: hand values (t = 89, 103, 200; n = 100)", t_window_hand),
        ("select_window: never an unlabelled sample, sorted, right size", t_window_never_unlabelled),
        ("select_window: keys and rows stay aligned", t_window_keys),
        ("fine_tune: one step per epoch, finite loss, weights move", t_fine_tune),
        ("run_stream: daily log columns and rows, errors in counts", t_daily_shape),
        ("run_stream: static never trains, forecasts = base model", t_static),
        ("run_stream: forecast logged before training (prequential)", t_prequential),
        ("run_stream: constant trains 255 days, skips 90..102", t_constant_skips),
        ("run_stream: skip_unchanged=False trains every day", t_no_skip),
        ("run_stream: every training window fully labelled", t_windows_labelled),
        ("run_stream: triggered fires after the step, episode k=7", t_triggered_after_step),
        ("run_stream: delay 30 trains on more post-step labels", t_triggered_delay),
        ("run_stream: same alarms under every policy", t_alarms_same_across_policies),
        ("toy stream: static error rises after the step", t_static_error_rises),
        ("toy stream: constant beats static well after the step", t_constant_adapts),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":  # hand values are for the t+7 v2 dataset
    import stream

    sys.exit(run_tests(stream, data_io.load_dataset(cfg.DATASET_ROOTS["v2"] / "all")))
