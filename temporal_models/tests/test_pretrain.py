"""Tests for the summer pre-training split, epoch search, and refit."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import pretrain  # noqa: E402


def toy_pre(n=76, first_origin=13, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 14, 8)).astype("float32")
    origin = np.arange(first_origin, first_origin + n)
    y = (0.9 * X[:, -1, 0] + 0.1 * rng.normal(size=n)).astype("float32")
    return {"X": X, "y": y, "y_raw": y * 4 + 20, "origin": origin, "target_day": origin + 7,
            "label_available": origin + 37, "label_day": np.full(n, first_origin + n - 1)}


def toy_build(input_shape):
    model = keras.Sequential([keras.Input(input_shape), keras.layers.LSTM(4), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse", metrics=["mae"])
    return model


def run_tests():
    failures = 0

    def run(name, check):
        nonlocal failures
        try:
            check()
            print(f"PASS  {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")

    def split_sizes_and_gap():
        train, val = pretrain.split_pretrain(toy_pre())
        assert np.array_equal(train["origin"], np.arange(13, 68))
        assert np.array_equal(val["origin"], np.arange(75, 89))
        assert train["target_day"].max() < val["origin"].min()

    def too_few_samples():
        try:
            pretrain.split_pretrain(toy_pre(n=21))
        except AssertionError:
            return
        raise AssertionError("21 samples should not cover 14 validation origins plus a 7-origin gap")

    def epoch_search():
        train, val = pretrain.split_pretrain(toy_pre())
        best, history = pretrain.find_epochs(toy_build, train, val, seed=0, ds=None,
                                            max_epochs=5, patience=2, batch_size=32)
        assert 1 <= best <= 5
        assert history["val_loss"][best - 1] == min(history["val_loss"])

    def refit_and_save():
        samples = toy_pre()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "toy.weights.h5"
            model, info = pretrain.pretrain(toy_build, samples, 0, path, ds=None, epochs=2)
            assert info["best_epoch"] == cfg.PRETRAIN_MIN_EPOCHS
            assert len(info["refit_history"]["loss"]) == info["best_epoch"]
            assert path.exists()
            restored = toy_build(samples["X"].shape[1:])
            restored.load_weights(path)
            assert all(np.array_equal(a, b) for a, b in zip(model.get_weights(), restored.get_weights()))

    for name, check in [
        ("summer split and leakage gap", split_sizes_and_gap),
        ("split rejects too few samples", too_few_samples),
        ("epoch search selects minimum validation loss", epoch_search),
        ("refit saves reloadable weights", refit_and_save),
    ]:
        run(name, check)
    print(f"\n{4 - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_tests())