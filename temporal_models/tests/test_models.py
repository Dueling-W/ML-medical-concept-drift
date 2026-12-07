"""Tests for model builders and fresh_copy."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import models  # noqa: E402


def small_config(**overrides):
    return {**cfg.MODEL, "layers": 1, "units": 32, "dropout": 0.2, **overrides}


def t_lstm_shape_compile_and_parameter_counts():
    config = small_config()
    model = models.build_lstm((14, 8), config, lr=2e-3)
    inputs = np.random.default_rng(0).normal(size=(5, 14, 8)).astype("float32")

    assert model.predict(inputs, verbose=0).shape == (5, 1)
    assert sum(np.prod(w.shape) for w in model.trainable_weights) == 5281
    assert isinstance(model.optimizer, keras.optimizers.Adam)
    assert np.isclose(float(keras.ops.convert_to_numpy(model.optimizer.learning_rate)), 2e-3)
    assert model.loss == "mse"
    assert model.layers[-1].activation.__name__ == "linear"

    two_layer = models.build_lstm((14, 8), small_config(layers=2))
    assert sum(np.prod(w.shape) for w in two_layer.trainable_weights) == 13601


def t_optional_dense_layer():
    model = models.build_lstm((14, 8), small_config(dense=True, dense_units=16))
    dense = [layer.activation.__name__ for layer in model.layers if isinstance(layer, keras.layers.Dense)]

    assert sum(np.prod(w.shape) for w in model.trainable_weights) == 5793
    assert dense == ["relu", "linear"]


def t_builders_and_attention_weights():
    inputs = np.random.default_rng(0).normal(size=(5, 14, 8)).astype("float32")
    for name in models.BUILDERS:
        model = models.builder(name, small_config())((14, 8))
        assert model.predict(inputs, verbose=0).shape == (5, 1)

    model = models.builder("attention_lstm", small_config())((14, 8))
    weights = keras.Model(model.input, model.get_layer("attn_weights").output).predict(inputs, verbose=0)
    assert weights.shape == (5, 14, 1)
    assert np.allclose(weights.sum(axis=1), 1)


def t_fresh_copy_restores_weights_with_new_optimizer():
    original = models.build_lstm((14, 8), small_config())
    inputs = np.random.default_rng(0).normal(size=(5, 14, 8)).astype("float32")
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "model.weights.h5"
        original.save_weights(path)

        restored = models.fresh_copy(path, "lstm", (14, 8), model_cfg=small_config(), lr=1e-2)
        independent = models.fresh_copy(path, "lstm", (14, 8), model_cfg=small_config(), lr=1e-2)

        assert np.allclose(original.predict(inputs, verbose=0), restored.predict(inputs, verbose=0), atol=1e-6)
        assert int(keras.ops.convert_to_numpy(restored.optimizer.iterations)) == 0
        before = independent.predict(inputs, verbose=0)
        for _ in range(5):
            restored.train_on_batch(inputs, np.zeros(5))
        assert np.array_equal(before, independent.predict(inputs, verbose=0))
        assert not np.allclose(before, restored.predict(inputs, verbose=0))

        try:
            models.fresh_copy(path, "lstm", (14, 8), model_cfg=small_config(units=16))
        except Exception:
            pass
        else:
            raise AssertionError("weights loaded into a model with a different unit count")


def run_tests():
    tests = [
        ("LSTM output, compile settings, and parameter counts", t_lstm_shape_compile_and_parameter_counts),
        ("optional Dense layer", t_optional_dense_layer),
        ("all builders and attention weights", t_builders_and_attention_weights),
        ("fresh_copy restores weights with a new optimizer", t_fresh_copy_restores_weights_with_new_optimizer),
    ]
    failures = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS  {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_tests())