"""
models.py -- the three forecasters and fresh_copy.

Every builder has the same signature and returns a new compiled model (Adam, MSE loss, MAE metric):
    build_xxx(input_shape, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR)
        input_shape = (14, 8); output = one value, the scaled count on day t+7

    builder("lstm")      -> one-argument build_fn(input_shape), what pretrain.pretrain expects
    fresh_copy(path, "lstm", input_shape)
                         -> new model with the pre-trained weights and a new optimizer at the
                            fine-tuning learning rate; one per condition, so all four start equal

Run `python temporal_models/models.py` for the build_lstm toy tests (TODO until you fill it in)
and the checks on the other builders and fresh_copy with the real dataset.
"""
import warnings

import numpy as np
import keras
from keras import layers

import config_train as cfg


def _compile(model, lr, model_cfg):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss=model_cfg["loss"], metrics=list(model_cfg["metrics"]))
    return model


def _dense_head(x, model_cfg):
    """Optional Dense layer after the recurrent part (model_cfg "dense", "dense_units", "dense_activation")."""
    if model_cfg.get("dense", False):
        x = layers.Dense(model_cfg["dense_units"], activation=model_cfg.get("dense_activation", "relu"))(x)
    return x


def build_lstm(input_shape, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR):
    """
    Stacked LSTM -> compiled Keras model, from your visibility model.

    model_cfg keys used: "layers", "units", "dropout", "loss", "metrics".
    """

    x = inputs = keras.Input(shape=input_shape)  # input_shape = (lookback, features)

    num_layers = model_cfg["layers"]
    for i in range(num_layers):
        last = (i == num_layers - 1) # return sequences in all but last layer
        x = layers.LSTM(model_cfg["units"], return_sequences = not last)(x) 

    x = _dense_head(x, model_cfg)
    x = layers.Dropout(model_cfg["dropout"])(x)
    outputs = layers.Dense(1)(x) # collapse to a single prediction
    model = keras.Model(inputs, outputs, name="lstm") 

    return _compile(model, lr, model_cfg)


def build_bilstm(input_shape, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR):
    """Bidirectional LSTM. Reading the 14-day window backwards uses only past days, so no leak."""
    x = inputs = keras.Input(shape=input_shape)
    n = model_cfg["layers"]
    for i in range(n):
        x = layers.Bidirectional(layers.LSTM(model_cfg["units"], return_sequences=i < n - 1))(x)
    x = _dense_head(x, model_cfg)
    x = layers.Dropout(model_cfg["dropout"])(x)
    outputs = layers.Dense(1)(x)
    return _compile(keras.Model(inputs, outputs, name="bilstm"), lr, model_cfg)


def build_attention_lstm(input_shape, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR):
    """
    LSTM over the window, then attention pooling: a learned score per day, softmax over the 14
    days, and the weighted sum of hidden states feeds the output. Built from standard layers
    only, so save_weights / load_weights need no custom objects.
    """
    x = inputs = keras.Input(shape=input_shape)
    for _ in range(model_cfg["layers"]):
        x = layers.LSTM(model_cfg["units"], return_sequences=True)(x)       # (batch, 14, units)
    scores = layers.Dense(1, activation="tanh", name="attn_score")(x)       # (batch, 14, 1)
    weights = layers.Softmax(axis=1, name="attn_weights")(scores)           # sums to 1 over days
    context = layers.Dot(axes=1)([weights, x])                              # (batch, 1, units)
    x = layers.Flatten()(context)
    x = _dense_head(x, model_cfg)
    x = layers.Dropout(model_cfg["dropout"])(x)
    outputs = layers.Dense(1)(x)
    return _compile(keras.Model(inputs, outputs, name="attention_lstm"), lr, model_cfg)


BUILDERS = {"lstm": build_lstm, "bilstm": build_bilstm, "attention_lstm": build_attention_lstm}


def builder(name, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR):
    """Model name -> build_fn(input_shape), the one-argument form pretrain.pretrain takes."""
    build = BUILDERS[name]
    return lambda input_shape: build(input_shape, model_cfg=model_cfg, lr=lr)


def fresh_copy(weights_path, name, input_shape, model_cfg=cfg.MODEL, lr=cfg.FINETUNE_LR):
    """
    Saved pre-trained weights -> a new model holding them, with a new Adam at the fine-tuning
    learning rate. The saved file also holds the pre-training optimizer's state; it is skipped
    on purpose, so every condition starts with an empty optimizer.
    """
    model = BUILDERS[name](input_shape, model_cfg=model_cfg, lr=lr)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        model.load_weights(weights_path)
    return model


# ----------------------------------------------------------------------------- tests
def _n_params(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def run_lstm_tests(mod):
    """build_lstm toy tests against `mod` (this module or a reference copy). Returns # failed."""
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

    one = {**cfg.MODEL, "layers": 1, "units": 32, "dropout": 0.2}
    two = {**one, "layers": 2}
    X = np.random.default_rng(0).normal(size=(5, 14, 8)).astype("float32")

    def t_output():
        m = mod.build_lstm((14, 8), one)
        out = m.predict(X, verbose=0)
        assert out.shape == (5, 1), f"output shape {out.shape}, expected (5, 1)"

    def t_params_one():
        n = _n_params(mod.build_lstm((14, 8), one))
        assert n == 5281, f"{n} trainable parameters, expected 5,281 (1 layer, 32 units)"

    def t_params_two():
        n = _n_params(mod.build_lstm((14, 8), two))
        assert n == 13601, f"{n} trainable parameters, expected 13,601 (2 layers): " \
                           "does every LSTM but the last return sequences?"

    def t_dropout():
        m = mod.build_lstm((14, 8), {**one, "dropout": 0.3})
        rates = [l.rate for l in m.layers if isinstance(l, layers.Dropout)]
        assert rates == [0.3], f"dropout layers {rates}, expected [0.3]"

    def t_compile():
        m = mod.build_lstm((14, 8), one, lr=2e-3)
        assert isinstance(m.optimizer, keras.optimizers.Adam), f"optimizer {type(m.optimizer).__name__}"
        lr = float(keras.ops.convert_to_numpy(m.optimizer.learning_rate))
        assert np.isclose(lr, 2e-3), f"learning rate {lr}, expected 0.002"
        assert m.loss == "mse", f"loss {m.loss}"
        loss, mae = m.train_on_batch(X, np.zeros(5))     # MSE loss and an MAE metric, in that order
        assert loss >= 0 and mae >= 0

    def t_linear_output():
        m = mod.build_lstm((14, 8), one)
        act = m.layers[-1].activation.__name__
        assert act == "linear", f"output activation {act}: a scaled count can be negative"

    def t_dense():
        m = mod.build_lstm((14, 8), {**one, "dense": True, "dense_units": 16, "dense_activation": "relu"})
        n = _n_params(m)
        assert n == 5793, f"{n} parameters with Dense(16), expected 5,793 (5,248 + 528 + 17)"
        acts = [l.activation.__name__ for l in m.layers if isinstance(l, layers.Dense)]
        assert acts == ["relu", "linear"], f"Dense activations {acts}"
        assert _n_params(mod.build_lstm((14, 8), {**one, "dense": False})) == 5281

    def t_builder():
        m = mod.builder("lstm", one)((14, 8))
        assert _n_params(m) == 5281

    for name, fn in [
        ("build_lstm: one output per sample", t_output),
        ("build_lstm: 1 layer x 32 units = 5,281 parameters", t_params_one),
        ("build_lstm: 2 layers stack (13,601 parameters)", t_params_two),
        ("build_lstm: one Dropout at the config rate", t_dropout),
        ("build_lstm: Adam at lr, MSE loss, MAE metric", t_compile),
        ("build_lstm: linear output", t_linear_output),
        ("build_lstm: optional Dense layer (config 'dense')", t_dense),
        ("builder('lstm') gives a one-argument build_fn", t_builder),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


def check_real(tmp_dir):
    """bilstm, attention_lstm and fresh_copy on the real dataset, plus sabotage cases."""
    import data_io

    ds = data_io.load_dataset()
    pre, st = ds["pretrain"], ds["stream"]
    shape = pre["X"].shape[1:]
    ok = True

    def report(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {msg}")

    for name in ("bilstm", "attention_lstm"):
        keras.utils.set_random_seed(0)
        m = builder(name)(shape)
        m.fit(pre["X"], pre["y"], epochs=30, batch_size=cfg.PRETRAIN_BATCH, verbose=0)
        pred = m.predict(st["X"], verbose=0)
        mae = np.abs(data_io.to_counts(m.predict(pre["X"], verbose=0)[:, 0], ds["scaler"]) - pre["y_raw"]).mean()
        report(pred.shape == (len(st["y"]), 1) and np.isfinite(pred).all(),
               f"{name}: {_n_params(m):,} params, stream predictions finite, summer fit MAE {mae:.2f} counts")

        path = tmp_dir / f"{name}.weights.h5"
        m.save_weights(path)
        a, b = fresh_copy(path, name, shape), fresh_copy(path, name, shape)
        same = np.allclose(m.predict(st["X"], verbose=0), a.predict(st["X"], verbose=0), atol=1e-6)
        report(same, f"{name}: fresh_copy predicts exactly like the saved model")
        lr = float(keras.ops.convert_to_numpy(a.optimizer.learning_rate))
        its = int(keras.ops.convert_to_numpy(a.optimizer.iterations))
        report(np.isclose(lr, cfg.FINETUNE_LR) and its == 0,
               f"{name}: fresh_copy optimizer is new (lr {lr:g}, {its} steps)")

        before = b.predict(st["X"][:20], verbose=0)
        for _ in range(5):
            a.train_on_batch(st["X"][:42], st["y"][:42])
        report(np.array_equal(before, b.predict(st["X"][:20], verbose=0)),
               f"{name}: fine-tuning one copy leaves another unchanged")
        moved = not np.allclose(m.predict(st["X"][:20], verbose=0), a.predict(st["X"][:20], verbose=0))
        report(moved, f"{name}: fine-tuning at lr {cfg.FINETUNE_LR:g} does change the copy")

    # attention weights are a distribution over the 14 days
    m = fresh_copy(tmp_dir / "attention_lstm.weights.h5", "attention_lstm", shape)
    w = keras.Model(m.input, m.get_layer("attn_weights").output).predict(st["X"][:10], verbose=0)
    report(w.shape == (10, 14, 1) and np.allclose(w.sum(1), 1), "attention_lstm: weights sum to 1 over the 14 days")

    # sabotage: weights saved by one architecture must not load into another
    # (Keras warns about skipped layers before it raises; those warnings are expected here)
    warnings.filterwarnings("ignore", message="Skipping nested container")
    try:
        fresh_copy(tmp_dir / "bilstm.weights.h5", "attention_lstm", shape)
        report(False, "sabotage: bilstm weights loaded into attention_lstm without an error")
    except Exception as e:
        report(True, f"sabotage: bilstm weights into attention_lstm refused ({type(e).__name__})")
    try:
        fresh_copy(tmp_dir / "bilstm.weights.h5", "bilstm", shape, model_cfg={**cfg.MODEL, "units": 16})
        report(False, "sabotage: 32-unit weights loaded into a 16-unit model without an error")
    except Exception as e:
        report(True, f"sabotage: 32-unit weights into a 16-unit model refused ({type(e).__name__})")
    print("\nreal-data checks: all pass" if ok else "\nreal-data checks: SOME FAILED")
    return ok


if __name__ == "__main__":
    import sys
    import tempfile
    from pathlib import Path

    print("== build_lstm (yours) ==")
    failed = run_lstm_tests(sys.modules[__name__])
    print("\n== bilstm, attention_lstm, fresh_copy on the real dataset ==")
    with tempfile.TemporaryDirectory() as d:
        ok = check_real(Path(d))
    sys.exit(failed or not ok)
