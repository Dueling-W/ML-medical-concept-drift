"""
pretrain_search.py -- keras tuner (Hyperband) search over pre-training settings, summer samples only.

Validation is split_pretrain's split: the last VAL_ORIGINS summer samples, with VAL_GAP samples
dropped before them, so no train label day falls inside the validation inputs. The stream (the
test set) never picks a setting.

Each trial runs EXECUTIONS_PER_TRIAL times from different initial weights, and its score is the
mean val MAE. The results file lists every trial's score in counts per day, next to two
baselines on the same validation block: the train mean, and a ridge regression on all inputs.

Run the ridge check before trusting a search. If ridge cannot beat the flat mean, the inputs hold
no signal the target can use, and the search only ranks noise (Week 6 Task 1: daily t+7 target,
summer, Nov 2026).

    python temporal_models/pretrain_search.py                    # search, then write the results
    python temporal_models/pretrain_search.py --baselines-only   # ridge vs mean check only

Output: tuning_results/tuning_results_<timestamp>.txt (relative to the working directory)
"""
import argparse
import json
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import keras
import keras_tuner as kt

import config_train as cfg
import data_io
import models
from pretrain import split_pretrain

EXECUTIONS_PER_TRIAL = 3                 # fits per trial, each from a new init; the score is their mean
RIDGE_PENALTIES = (1.0, 10.0, 100.0)     # the best of these is the ridge baseline (favours ridge a little)
BASELINE_BLOCKS = 3                      # rolling validation blocks for the ridge vs mean check


def model_builder(hp, num_features):
    """num_features is fixed with functools.partial in main, so the dataset loads only once."""
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(None, num_features)))

    # lstm layer, tune units
    GRID = cfg.PRETRAIN_GRID
    lstm_units = hp.Choice('units', values=GRID["units"])  
    layers = hp.Choice('layers', values=GRID["layers"])

    for i in range(layers):
        last = (i == layers - 1) # return sequences in all but last layer
        model.add(keras.layers.LSTM(units=lstm_units, return_sequences=not last))

    # true/false choice for dense layer
    if(hp.Boolean("dense")): 
        # dense layer, tune units // 2
        dense_units = [x // 2 for x in GRID["units"]] # drop complexity
        dense_units = hp.Choice('dense_units', values=dense_units)
        model.add(keras.layers.Dense(units=dense_units, activation=cfg.MODEL["dense_activation"])) # relu fine, leaky_relu viable 

    # dropout choice from list
    dropout = hp.Choice('dropout', values=GRID["dropout"]) 
    model.add(keras.layers.Dropout(rate=dropout))

    # output layer
    model.add(keras.layers.Dense(1))

    hp_learning_rate = hp.Choice("learning_rate", values=GRID["lr"])

    model = models._compile(model, lr=hp_learning_rate, model_cfg=cfg.MODEL)

    return model


def baselines(pre, scaler, n_blocks=BASELINE_BLOCKS, penalties=RIDGE_PENALTIES):
    """
    MAE in counts per day of two simple forecasts, averaged over n_blocks rolling validation
    blocks of VAL_ORIGINS samples. Each block trains on every sample before it, minus a VAL_GAP
    gap; the last block is split_pretrain's split. One 14-sample block is too noisy to decide
    whether a search is worth running.
        mean_mae    the train mean of y
        ridge_mae   ridge regression on every input value (X flattened); the penalty with the
                    lowest average over the blocks
    """
    sd, n = scaler[1], len(pre["y"])

    def design(X):
        return np.c_[np.ones(len(X)), X.reshape(len(X), -1)]

    mean_maes, ridge_maes = [], {lam: [] for lam in penalties}
    for k in range(n_blocks):
        val_start = n - (n_blocks - k) * cfg.VAL_ORIGINS
        train_end = val_start - cfg.VAL_GAP
        assert train_end > 0, f"{n_blocks} blocks of {cfg.VAL_ORIGINS} leave block {k} no train samples"
        tr, va = slice(0, train_end), slice(val_start, val_start + cfg.VAL_ORIGINS)
        y_tr, y_va = pre["y"][tr], pre["y"][va]
        mean_maes.append(np.abs(y_va - y_tr.mean()).mean() * sd)

        A, B = design(pre["X"][tr]), design(pre["X"][va])
        no_penalty_on_intercept = np.eye(A.shape[1])
        no_penalty_on_intercept[0, 0] = 0
        for lam in penalties:
            w = np.linalg.solve(A.T @ A + lam * no_penalty_on_intercept, A.T @ y_tr)
            ridge_maes[lam].append(np.abs(y_va - B @ w).mean() * sd)

    best = min(penalties, key=lambda lam: np.mean(ridge_maes[lam]))
    return {"mean_mae": float(np.mean(mean_maes)), "ridge_mae": float(np.mean(ridge_maes[best])),
            "ridge_penalty": best, "n_blocks": n_blocks,
            "per_block": [(float(m), float(r)) for m, r in zip(mean_maes, ridge_maes[best])],
            "last_block_mean_mae": float(mean_maes[-1])}


def trial_table(tuner, scaler):
    """Every finished trial, best first -> list of (val MAE in counts, Hyperband epochs, hyperparameters)."""
    trials = tuner.oracle.get_best_trials(num_trials=len(tuner.oracle.trials))
    rows = []
    for t in trials:
        if t.score is None:
            continue
        hps = {k: v for k, v in t.hyperparameters.values.items() if not k.startswith("tuner/")}
        rows.append((t.score * scaler[1], t.hyperparameters.values.get("tuner/epochs"), hps))
    return rows


def write_test_results(optimal_values, tuner, search_space, base=None, trials=None):

    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path("tuning_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"tuning_results_{timestamp_str}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"KERAS TUNER RUN RESULTS - {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        if base is not None:
            f.write(f"--- RIDGE VS MEAN CHECK (average of {base['n_blocks']} validation blocks, counts per day) ---\n")
            f.write(f"flat train mean: {base['mean_mae']:.3f}\n")
            f.write(f"ridge, all inputs (penalty {base['ridge_penalty']:g}): {base['ridge_mae']:.3f}\n")
            f.write("per block (mean, ridge): "
                    + ", ".join(f"({m:.2f}, {r:.2f})" for m, r in base["per_block"]) + "\n")
            if base["ridge_mae"] >= base["mean_mae"]:
                f.write("NOTE: ridge does not beat the flat mean -- the search below likely ranks noise.\n")
            f.write("\n")

        f.write("--- OPTIMAL HYPERPARAMETERS ---\n")
        for param, value in optimal_values.items():
            f.write(f"{param}: {value}\n")
        f.write("\n")

        if trials:
            f.write(f"--- ALL TRIALS, best first (val MAE in counts on the last block, mean of "
                    f"{EXECUTIONS_PER_TRIAL} fits; each fit scored at its best epoch, so a little optimistic) ---\n")
            if base is not None:
                f.write(f"flat mean on this block: {base['last_block_mean_mae']:.3f}\n")
            for score, epochs, hps in trials:
                vs_mean = f"  ({score - base['last_block_mean_mae']:+.3f} vs mean)" if base is not None else ""
                f.write(f"{score:.3f}{vs_mean}  epochs {epochs}  {hps}\n")
            f.write("\n")

        f.write("--- SEARCH SPACE / PARAMETER GRID ---\n")
        for hp in tuner.oracle.hyperparameters.space:
            config = hp.get_config()
            # Extracts name, type, and bounds/choices
            f.write(f"Parameter: {config.get('name')}\n")
            f.write(f"  Type: {config.get('class_name', type(hp).__name__)}\n")
            
            # Capture ranges or categorical choices
            if "values" in config:
                f.write(f"  Choices: {config['values']}\n")
            else:
                min_v = config.get("min_value")
                max_v = config.get("max_value")
                step = config.get("step")
                sampling = config.get("sampling", "linear")
                f.write(f"  Range: [{min_v}, {max_v}] (step={step}, sampling={sampling})\n")
            f.write(f"  Default: {config.get('default')}\n\n")

        f.write("--- RAW SEARCH SPACE CONFIG (JSON) ---\n")
        f.write(json.dumps(search_space, indent=2))
        f.write("\n")

    print(f"Results successfully saved to {filename}")


def main(argv=None):
    p = argparse.ArgumentParser(description="keras tuner search over pre-training settings (summer only)")
    p.add_argument("--baselines-only", action="store_true", help="print the ridge vs mean check and stop")
    a = p.parse_args(argv)

    ds = data_io.load_dataset()
    pre = data_io.pretrain_set(ds)
    # last 14 samples validate; the 7 before them are dropped so no train label falls inside them
    train, val = split_pretrain(pre)

    base = baselines(pre, ds["scaler"])
    print(f"Ridge vs mean, average of {base['n_blocks']} validation blocks: flat mean MAE "
          f"{base['mean_mae']:.3f}, ridge MAE {base['ridge_mae']:.3f} (penalty {base['ridge_penalty']:g})")
    if base["ridge_mae"] >= base["mean_mae"]:
        print("Ridge does not beat the flat mean: the inputs hold little usable signal for this target.")
    if a.baselines_only:
        return base

    tuner = kt.Hyperband(
        partial(model_builder, num_features=pre["X"].shape[2]),
        objective="val_mae",
        max_epochs=15,
        factor=3,
        executions_per_trial=EXECUTIONS_PER_TRIAL,
        seed=0,
        directory='pre_train_out',
        overwrite=True
    )

    stop_early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.PRETRAIN_PATIENCE)

    tuner.search(train["X"], train["y"], validation_data=(val["X"], val["y"]),
                 epochs=50, callbacks=[stop_early])

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    optimal_values = best_hps.values

    search_space = [hp.get_config() for hp in tuner.oracle.hyperparameters.space]

    write_test_results(optimal_values, tuner, search_space, base=base,
                       trials=trial_table(tuner, ds["scaler"]))


if __name__ == "__main__":
    main()
