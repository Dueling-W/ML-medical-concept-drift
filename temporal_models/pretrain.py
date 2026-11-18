"""
pretrain.py -- pre-train one model on the summer samples (steps 2-3 of the design).

Decision 3 (settled 2026-11-03): early stopping on the last 14 summer origins only picks the
epoch count; the model is then rebuilt from the same seed and refit on all 76 samples for that
many epochs, and those weights are saved. Every condition in the stream starts from them.

    pre = data_io.pretrain_set(ds)
    model, info = pretrain(models.build_lstm_fn, pre, seed=0, weights_path=OUT / "lstm_s0.weights.h5")

build_fn(input_shape) -> a new compiled Keras model (MSE loss, MAE metric). It takes only the
input shape, so pretrain can rebuild the model for the refit; models.py will provide these.

A "samples" dict holds equal-length arrays, one row per sample, sorted by origin:
    X (n, 14, 8), y (n,), y_raw, origin, target_day, label_available, label_day

Run `python temporal_models/pretrain.py` for the toy tests (TODO until you fill a function in).
"""
import time

import matplotlib.pyplot as plt
import data_io

import numpy as np
import keras
from pathlib import Path

import config_train as cfg

import datetime as dt


def take(samples, idx):
    """samples dict, index array -> samples dict holding only those rows (given helper)."""
    return {k: v[idx] for k, v in samples.items()}


def split_pretrain(pre, val_origins=cfg.VAL_ORIGINS, gap=cfg.VAL_GAP):
    """
    Pre-train samples -> (train, val), both samples dicts.

        val   = the last `val_origins` samples
        gap   = the `gap` samples before val, dropped
        train = everything before the gap

    The gap (H = 7) makes every train label day come before the first validation origin, so the
    epoch search never fits a count it is later scored on as input.

    Pseudo-code:
        1. n = number of samples
        2. assert n > val_origins + gap (message with both numbers)
        3. val_idx   = the last val_origins positions        (n - val_origins .. n - 1)
        4. train_idx = the first n - val_origins - gap positions
        5. return take(pre, train_idx), take(pre, val_idx)

    Check by hand on the real data (origins 13..88):
        val origins 75..88 (14), dropped 68..74 (7), train origins 13..67 (55);
        last train target_day = 74 < 75 = first val origin.
    """

    n = len(pre["y"])
    
    assert n > val_origins + gap, (
        f"Sample count {n} must be greater than val_origins ({val_origins}) + gap ({gap})"
    )

    train_idx = slice(0, n - val_origins - gap)
    val_idx = slice(n - val_origins, n)

    return take(pre, train_idx), take(pre, val_idx)


def find_epochs(build_fn, train, val, seed, ds, model_name="None", max_epochs=cfg.PRETRAIN_MAX_EPOCHS,
                patience=cfg.PRETRAIN_PATIENCE, batch_size=cfg.PRETRAIN_BATCH):
    """
    Epoch search: fit on train with early stopping on val -> (best_epoch, history dict).

    best_epoch counts from 1: best_epoch = 1 means the lowest val_loss came after the first epoch.

    Pseudo-code:
        1. keras.utils.set_random_seed(seed)                      (seeds Python, NumPy and TF)
        2. model = build_fn(train["X"].shape[1:])
        3. early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                 restore_best_weights=True)
        4. h = model.fit(train X, train y, validation_data=(val X, val y), epochs=max_epochs,
                         batch_size=batch_size, callbacks=[early], shuffle=True, verbose=0)
        5. best_epoch = position of the smallest h.history["val_loss"], plus 1
        6. return best_epoch, h.history

    Check: len(history["val_loss"]) <= best_epoch + patience, and history["val_loss"][best_epoch - 1]
    is the minimum.
    """

    keras.utils.set_random_seed(seed) 
    model = build_fn(train["X"].shape[1:])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    h = model.fit(train["X"], train["y"], validation_data=(val["X"], val["y"]), epochs=max_epochs, batch_size=batch_size, callbacks=[early], shuffle=True, verbose=0) # silent 
    loss = h.history["val_loss"]
    best_epoch = int(np.argmin(loss)) + 1 # best stopping epoch is when validation loss is lowest

    # just save lstm pre-train (for an example)
    if(model_name == "lstm"):
        time_now = dt.datetime.now().isoformat(timespec="seconds") 
        filename = f'{model_name}_pretrain_' + str(time_now)
        history_graph(h, filename, ds)


    return best_epoch, h.history


def history_graph(history, filename, ds):

    title = 'Model Pre-Training'
    fig = plt.figure()
    #fig.suptitle(title, fontsize=14, fontweight='bold')
    ax1 = fig.add_subplot(2,1,1)
    ax1.plot(history.history['loss'])
    ax1.plot(history.history['val_loss'])
    ax1.set_ylabel('Loss')
    ax1.legend(['train', 'validation'], loc='upper right')
    ax1.set_title(title, fontsize=14, fontweight='bold')

    sd = ds["scaler"][1]                                  # target SD in counts (weekly: 31.9)
    mae_counts = np.asarray(history.history["mae"]) * sd
    val_mae_counts = np.asarray(history.history["val_mae"]) * sd

    ax2 = fig.add_subplot(2,1,2)
    ax2.plot(mae_counts)
    ax2.plot(val_mae_counts)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (patients)')
    ax2.legend(['train', 'validation'], loc='upper right')

    graph_name = f'{filename}.png'
    plt.savefig(f'results/pretrain_graphs/{graph_name}')


def pretrain(build_fn, pre, seed, weights_path, ds, epochs=None, model_name=None, **search_kw):
    """
    Pre-train samples -> (model, info), and save the model's weights to weights_path.

    info = {"best_epoch": int, "search_history": dict, "refit_history": dict, "seconds": float}
    search_kw is passed on to find_epochs (the tests use it for short runs).
    epochs: a fixed epoch count (cfg.PRETRAIN_FIXED_EPOCHS) skips steps 1-2; best_epoch is then
    that count and search_history is {"val_loss": []}.
    """

    if epochs is None:
        train, val = split_pretrain(pre)
        best, search_hist = find_epochs(build_fn, train, val, seed, ds, model_name, **search_kw)
    else:
        best, search_hist = int(epochs), {"val_loss": []}
    keras.utils.set_random_seed(seed)
    model = build_fn(pre["X"].shape[1:]) 

    # add minimum epochs (seed outlier fix)
    best = best if best >= cfg.PRETRAIN_MIN_EPOCHS else cfg.PRETRAIN_MIN_EPOCHS

    t0 = time.time()
    h = model.fit(pre["X"], pre["y"], epochs=best, batch_size=cfg.PRETRAIN_BATCH, shuffle=True, verbose=0)
    seconds = time.time() - t0

    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(weights_path)

    return model, {"best_epoch": best, "search_history": search_hist, "refit_history": h.history, "seconds": float(seconds)}

# ----------------------------------------------------------------------------- toy tests
def _toy_pre(n=76, first_origin=13, seed=0):
    """Fake pre-train samples shaped like the real ones; y depends on the last input value."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 14, 8)).astype("float32")
    origin = np.arange(first_origin, first_origin + n)
    y = (0.9 * X[:, -1, 0] + 0.1 * rng.normal(size=n)).astype("float32")
    return {"X": X, "y": y, "y_raw": y * 4 + 20, "origin": origin, "target_day": origin + 7,
            "label_available": origin + 37, "label_day": np.full(n, first_origin + n - 1)}


def _toy_build(input_shape):
    """Tiny stand-in for models.build_lstm, so these tests do not depend on models.py."""
    m = keras.Sequential([keras.Input(input_shape), keras.layers.LSTM(4), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse", metrics=["mae"])
    return m


def run_tests(mod, tmp_dir):
    """Runs every toy test against `mod` (this module, or a reference copy). Returns # failed."""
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
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""))

    pre = _toy_pre()
    short = {"max_epochs": 30, "patience": 4}

    def t_split_sizes():
        tr, va = mod.split_pretrain(pre)
        assert list(va["origin"]) == list(range(75, 89)), f"val origins {va['origin'][[0, -1]]}"
        assert list(tr["origin"]) == list(range(13, 68)), f"train origins {tr['origin'][[0, -1]]}"

    def t_split_gap():
        tr, va = mod.split_pretrain(pre)
        assert tr["target_day"].max() < va["origin"].min(), \
            f"last train target {tr['target_day'].max()} >= first val origin {va['origin'].min()}"

    def t_split_aligned():
        tr, va = mod.split_pretrain(pre)
        assert set(tr) == set(pre), f"keys {sorted(tr)}"
        assert np.array_equal(tr["y"], pre["y"][:55]) and np.array_equal(va["X"], pre["X"][-14:])

    def t_split_other_size():
        tr, va = mod.split_pretrain(_toy_pre(n=30), val_origins=5, gap=3)
        assert (len(tr["y"]), len(va["y"])) == (22, 5), f"got {(len(tr['y']), len(va['y']))}"

    def t_split_too_few():
        try:
            mod.split_pretrain(_toy_pre(n=21))
        except AssertionError:
            return
        raise AssertionError("21 samples with val 14 + gap 7 should raise AssertionError")

    def t_find_epochs():
        tr, va = mod.split_pretrain(pre)
        best, h = mod.find_epochs(_toy_build, tr, va, seed=0, **short)
        vl = h["val_loss"]
        assert 1 <= best <= short["max_epochs"], f"best_epoch {best}"
        assert vl[best - 1] == min(vl), f"val_loss at best_epoch {vl[best - 1]:.4f}, min {min(vl):.4f}"
        assert len(vl) <= best + short["patience"], f"{len(vl)} epochs run, best {best}"

    def t_pretrain():
        path = tmp_dir / "toy.weights.h5"
        model, info = mod.pretrain(_toy_build, pre, 0, path, **short)
        assert len(info["refit_history"]["loss"]) == info["best_epoch"], "refit ran a different epoch count"
        assert "val_loss" not in info["refit_history"], "the refit should not use validation data"
        assert path.exists(), f"no weights at {path}"
        fresh = _toy_build(pre["X"].shape[1:])
        fresh.load_weights(path)
        p1, p2 = model.predict(pre["X"], verbose=0), fresh.predict(pre["X"], verbose=0)
        assert np.allclose(p1, p2, atol=1e-6), "reloaded weights predict differently"
        assert info["seconds"] > 0

    def t_pretrain_seeded():
        a, _ = mod.pretrain(_toy_build, pre, 3, tmp_dir / "a.weights.h5", **short)
        b, _ = mod.pretrain(_toy_build, pre, 3, tmp_dir / "b.weights.h5", **short)
        pa, pb = a.predict(pre["X"], verbose=0), b.predict(pre["X"], verbose=0)
        assert np.allclose(pa, pb, atol=1e-5), f"same seed, max difference {np.abs(pa - pb).max():.2e}"

    def t_pretrain_same_init():
        inits = []

        def recording_build(shape):
            m = _toy_build(shape)
            inits.append([w.copy() for w in m.get_weights()])
            return m

        mod.pretrain(recording_build, pre, 5, tmp_dir / "c.weights.h5", **short)
        assert len(inits) == 2, f"build_fn called {len(inits)} times, expected 2 (search, refit)"
        assert all(np.array_equal(a, b) for a, b in zip(*inits)), \
            "the refit starts from a different init than the search: reseed before building it"

    for name, fn in [
        ("split_pretrain: 55 train (13-67), 14 val (75-88)", t_split_sizes),
        ("split_pretrain: train labels end before val starts", t_split_gap),
        ("split_pretrain: rows and keys stay aligned", t_split_aligned),
        ("split_pretrain: other sizes (30, val 5, gap 3)", t_split_other_size),
        ("split_pretrain: too few samples raises", t_split_too_few),
        ("find_epochs: best_epoch is the val_loss minimum", t_find_epochs),
        ("pretrain: refit runs best_epoch epochs, weights reload", t_pretrain),
        ("pretrain: same seed gives the same model", t_pretrain_seeded),
        ("pretrain: refit starts from the search's init", t_pretrain_same_init),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":
    import sys
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        sys.exit(run_tests(sys.modules[__name__], Path(d)))
