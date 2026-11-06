"""
pretrain_search.py -- grid search over pre-training settings, scored on the summer samples only.

With the Week 5 settings, early stopping ends after 1-7 epochs and the static model is no better
than a flat summer mean. This script scores many settings on validation blocks inside the summer,
so the stream (the test set) never picks a setting.

How one setting is scored:
    folds    rolling-origin splits of the 76 summer samples (make_folds). Each fold trains on
             everything before a 7-sample gap and validates on the next 14 samples. The last fold
             is exactly split_pretrain's split.
    seeds    PRETRAIN_SEARCH["seeds"]; for each fold and seed, pretrain.find_epochs (early stopping)
    score    validation MAE in counts at the best epoch, next to two baselines on the same block:
             the train mean, and the train mean per weekday (baselines)
    summary  mean over folds and seeds; skill = val MAE / flat-mean MAE (below 1 beats the mean)

The summer is close to pure counting noise (SD 0.91 x Poisson), so read every score next to its
baselines and its seed SD. The val MAE is taken at the epoch picked on the same block, so it is
a little optimistic, about equally for every setting.

    python temporal_models/pretrain_search.py                       # full grid from config_train
    python temporal_models/pretrain_search.py --limit 4 --tag smoke # first 4 settings only

Output: results/temporal_models/pretrain_search/<tag>/
    config.json   grid, search settings, every config_train setting, run info
    rows.csv      one row per setting x fold x seed (appended as it goes)
    summary.csv   one row per setting, lowest val MAE first

You write: expand_grid, make_folds, score_config, summarize_scores.
Given:     baselines, split_setting, run_search, main.
Tests:     python temporal_models/tests/test_pretrain_search.py
"""
import argparse
import itertools
import time

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import keras_tuner as kt

import config_train as cfg
import data_io
import models
from pretrain import take, find_epochs   # call find_epochs by this name: the tests swap in a fake

WEEKDAY_CH = slice(1, 8)                 # X channels 1-7: weekday one-hot, Monday first


def model_builder(hp): 

    ds = data_io.load_dataset()
    pre = data_io.pretrain_set(ds)

    num_features = pre["X"].shape[2]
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

def write_test_results(optimal_values, tuner, search_space): 

    now = datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path("tuning_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"tuning_results_{timestamp_str}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"KERAS TUNER RUN RESULTS - {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write("--- OPTIMAL HYPERPARAMETERS ---\n")
        for param, value in optimal_values.items():
            f.write(f"{param}: {value}\n")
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


def main():

    tuner = kt.Hyperband(
        model_builder,
        objective="val_mae",
        max_epochs=15,
        factor=3,
        directory='pre_train_out',
        overwrite=True
    )

    stop_early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.PRETRAIN_PATIENCE)


    ds = data_io.load_dataset()
    pre = data_io.pretrain_set(ds)

    tuner.search(pre["X"], pre["y"], epochs=50, validation_split=.15, callbacks=[stop_early])

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0] 
    optimal_values = best_hps.values

    search_space = [hp.get_config() for hp in tuner.oracle.hyperparameters.space]

    write_test_results(optimal_values, tuner, search_space)




if __name__ == "__main__":
    main()
