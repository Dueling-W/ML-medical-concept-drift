"""
pretrain.py -- pre-train one model on the summer samples (steps 2-3 of the design).

Early stopping on the last summer origins selects the epoch count; the model is rebuilt from the
same seed and refit on all eligible pre-train samples. Every stream condition starts from those weights.

    pre = data_io.pretrain_set(ds)
    model, info = pretrain(models.builder("lstm"), pre, seed=0,
                           weights_path=OUT / "lstm_s0.weights.h5", ds=ds)

build_fn(input_shape) -> a new compiled Keras model (MSE loss, MAE metric). It takes only the
input shape, so pretrain can rebuild the model for the refit; models.py will provide these.

A "samples" dict holds equal-length arrays, one row per sample, sorted by origin:
    X (n, lookback, channels), y (n,), y_raw, origin, target_day, label_available, label_day

Tests: `temporal_models/tests/test_pretrain.py`.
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

    Raises AssertionError when the requested validation set and gap leave no training samples.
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

    `best_epoch` is one-based and identifies the minimum validation loss in the returned history.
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
