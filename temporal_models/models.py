"""
models.py -- the three forecasters and fresh_copy.

Every builder has the same signature and returns a new compiled model (Adam, MSE loss, MAE metric):
    build_xxx(input_shape, model_cfg=cfg.MODEL, lr=cfg.PRETRAIN_LR)
        input_shape = (lookback, channels); output = one scaled target value from the selected dataset

    builder("lstm")      -> one-argument build_fn(input_shape), what pretrain.pretrain expects
    fresh_copy(path, "lstm", input_shape)
                         -> new model with the pre-trained weights and a new optimizer at the
                            fine-tuning learning rate; one per condition, so all four start equal

Builders are covered in `tests/test_models.py`.
"""
import warnings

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
    """Stacked LSTM returning one compiled prediction model."""
    x = inputs = keras.Input(shape=input_shape)
    num_layers = model_cfg["layers"]
    for i in range(num_layers):
        x = layers.LSTM(model_cfg["units"], return_sequences=i < num_layers - 1)(x)
    x = _dense_head(x, model_cfg)
    x = layers.Dropout(model_cfg["dropout"])(x)
    outputs = layers.Dense(1)(x)
    return _compile(keras.Model(inputs, outputs, name="lstm"), lr, model_cfg)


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
    """LSTM over the window with learned attention pooling across its days."""
    x = inputs = keras.Input(shape=input_shape)
    for _ in range(model_cfg["layers"]):
        x = layers.LSTM(model_cfg["units"], return_sequences=True)(x)
    scores = layers.Dense(1, activation="tanh", name="attn_score")(x)
    weights = layers.Softmax(axis=1, name="attn_weights")(scores)
    context = layers.Dot(axes=1)([weights, x])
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