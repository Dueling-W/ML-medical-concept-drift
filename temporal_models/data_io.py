"""
data_io.py -- load the P&I dataset for the stream pipeline and check it.

    ds = load_dataset()
    ds["pretrain"], ds["stream"]   dicts of arrays, one row per sample, sorted by origin:
        X (n, 14, 8) scaled, y (n,) scaled, y_raw (n,) counts,
        origin, target_day, label_available, label_day   (all composite-calendar slots 0..363)
    ds["pool"]                     pretrain + stream joined: what select_window draws from
    ds["scaler"]                   (mean, sd) of the count, fitted on pre-train days only
    ds["slot_month"], ds["slot_date"]   month (int) and "MM-DD" for each of the 364 slots
    ds["meta"]                     metadata.json

label_day is the first stream day a sample's label may be used for fine-tuning:
    stream samples:   label_available (origin + 7 + 30)
    pretrain samples: first stream origin - 1, i.e. known before the stream starts
                      (summer is history with complete labels; pre-training already used them)

Run `python temporal_models/data_io.py` to load the real dataset, print a summary, and run the
sabotage tests (each corrupts one thing and expects load_dataset's checks to fail).
"""
import json

import numpy as np
import pandas as pd

import config_train as cfg

KEYS = ("X", "y", "y_raw", "origin", "target_day", "label_available")


def load_dataset(folder=cfg.DATASET_DIR, check=True):
    """dataset.npz, metadata.json, features.csv -> ds dict (see module docstring)."""
    npz = np.load(folder / "dataset.npz")
    meta = json.loads((folder / "metadata.json").read_text())
    cal = pd.read_csv(folder / "features.csv", usecols=["slot", "date", "month"])

    ds = {"meta": meta, "scaler": tuple(meta["scaler"]["count"])}
    for split in ("pretrain", "stream"):
        ds[split] = {k: npz[f"{k}_{split}"] for k in KEYS}

    first_stream = int(ds["stream"]["origin"][0])
    ds["pretrain"]["label_day"] = np.full(len(ds["pretrain"]["y"]), first_stream - 1)
    ds["stream"]["label_day"] = ds["stream"]["label_available"].copy()
    ds["pool"] = {k: np.concatenate([ds["pretrain"][k], ds["stream"][k]]) for k in ds["stream"]}
    ds["slot_month"] = cal["month"].to_numpy()
    ds["slot_date"] = cal["date"].to_numpy()

    if check:
        check_dataset(ds)
    return ds


def pretrain_set(ds):
    """ds -> the pre-train samples (summer origins, label day before the stream starts)."""
    return ds["pretrain"]


def to_counts(y_scaled, scaler):
    """Scaled y (any shape) -> counts per day, using the pre-train mean and SD."""
    mean, sd = scaler
    return np.asarray(y_scaled, dtype=float) * sd + mean


def from_counts(counts, scaler):
    """Counts -> scaled values (inverse of to_counts)."""
    mean, sd = scaler
    return (np.asarray(counts, dtype=float) - mean) / sd


def check_dataset(ds):
    """Raise AssertionError with a message if the dataset breaks any rule the stream relies on."""
    m = ds["meta"]
    L, H, D = m["lookback"], m["horizon"], m["label_delay"]
    n_ch = len(m["channels"])
    pre, st = ds["pretrain"], ds["stream"]
    weekday_ch = [i for i, c in enumerate(m["channels"]) if c.startswith("weekday_")]
    assert m["channels"][0] == "pi_asof" and len(weekday_ch) == 7, f"channels {m['channels']}"

    for name, s in (("pretrain", pre), ("stream", st)):
        n = len(s["y"])
        assert n == m["n_samples"][name], f"{name}: {n} samples, metadata says {m['n_samples'][name]}"
        assert s["X"].shape == (n, L, n_ch), f"{name}: X shape {s['X'].shape}, expected {(n, L, n_ch)}"
        assert all(len(s[k]) == n for k in s), f"{name}: arrays differ in length"
        assert np.isfinite(s["X"]).all() and np.isfinite(s["y"]).all(), f"{name}: NaN or inf in X or y"
        assert (np.diff(s["origin"]) == 1).all(), f"{name}: origins not consecutive days"
        assert (s["target_day"] == s["origin"] + H).all(), f"{name}: target_day != origin + {H}"
        assert (s["label_available"] == s["target_day"] + D).all(), f"{name}: label_available != target + {D}"
        assert np.allclose(to_counts(s["y"], ds["scaler"]), s["y_raw"]), f"{name}: y_raw != to_counts(y)"
        assert np.allclose(s["y_raw"], np.round(s["y_raw"])), f"{name}: y_raw not whole counts"
        wd = s["X"][:, :, weekday_ch]
        assert np.allclose(wd.sum(-1), 1) and np.isin(wd, (0, 1)).all(), f"{name}: weekday not one-hot"
        # the weekday of the last timestep advances one day per origin
        assert (np.diff(wd[:, -1].argmax(-1)) % 7 == 1).all(), f"{name}: weekday out of step with origin"

    assert st["origin"][0] == pre["origin"][-1] + 1, "stream does not start the day after pre-train ends"
    assert pre["target_day"].max() < st["target_day"].min(), "a pre-train target falls in the stream"
    assert ds["slot_month"][st["target_day"][0]] == 9, "first stream target is not in September"
    assert (pre["label_day"] < st["origin"][0]).all(), "a pre-train label is not known before the stream"
    assert (st["label_day"] > st["origin"]).all(), "a stream label is usable on or before its origin"

    if "temp_normal" in m["channels"]:
        tc = m["channels"].index("temp_normal")
        tp = pre["X"][:, :, tc].mean()
        tw = st["X"][:, :, tc][np.isin(ds["slot_month"][st["origin"]], (12, 1, 2))].mean()
        assert tw < tp, f"temp_normal: winter ({tw:.2f}) not colder than summer ({tp:.2f})"
    assert abs(pre["y"].mean()) < 0.5 and 0.5 < pre["y"].std() < 1.5, "y not on the pre-train scale"


def summary(ds):
    m = ds["meta"]
    pre, st = ds["pretrain"], ds["stream"]
    d = ds["slot_date"]
    print(f"scaler (count): mean {ds['scaler'][0]:.2f}, sd {ds['scaler'][1]:.2f}")
    for name, s in (("pretrain", pre), ("stream", st)):
        print(f"{name:8s} n={len(s['y']):3d}  origins {d[s['origin'][0]]}..{d[s['origin'][-1]]}"
              f"  targets {d[s['target_day'][0]]}..{d[s['target_day'][-1]]}"
              f"  y_raw mean {s['y_raw'].mean():.1f}")
    usable = st["label_day"] <= st["origin"][-1]
    print(f"stream labels usable inside the stream: {usable.sum()} of {len(usable)}"
          f" (first on day {st['label_day'][0]} = {d[st['label_day'][0]]})")
    print(f"channels: {m['channels']}")


# ----------------------------------------------------------------------------- sabotage tests
def _expect_fail(name, ds, mutate):
    bad = {k: ({kk: vv.copy() for kk, vv in v.items()} if isinstance(v, dict) and k != "meta" else v)
           for k, v in ds.items()}
    mutate(bad)
    try:
        check_dataset(bad)
    except AssertionError as e:
        print(f"PASS  {name:34s} -> {e}")
        return True
    print(f"FAIL  {name:34s} -> checks did not catch it")
    return False


if __name__ == "__main__":
    ds = load_dataset()
    summary(ds)
    print("\nreal dataset: all checks pass\n")

    def shift_label(b): b["stream"]["label_available"][5] -= 1
    def drop_origin(b):
        for k in b["stream"]:
            b["stream"][k] = np.delete(b["stream"][k], 10, axis=0)
        b["meta"] = {**b["meta"], "n_samples": {**b["meta"]["n_samples"], "stream": 267}}
    def wrong_scale(b): b["stream"]["y_raw"][0] += 1
    def nan_x(b): b["pretrain"]["X"][3, 2, 0] = np.nan
    def bad_weekday(b): b["stream"]["X"][20, -1, 1:] = np.roll(b["stream"]["X"][20, -1, 1:], 1)
    def pre_label_late(b): b["pretrain"]["label_day"][-1] = b["stream"]["origin"][0]
    def target_off(b): b["pretrain"]["target_day"][0] += 1

    ok = all(_expect_fail(n, ds, f) for n, f in [
        ("label available a day early", shift_label),
        ("missing stream origin", drop_origin),
        ("y_raw off by one count", wrong_scale),
        ("NaN in X", nan_x),
        ("weekday out of step", bad_weekday),
        ("pre-train label known too late", pre_label_late),
        ("target day off by one", target_off),
    ])
    assert np.allclose(from_counts(to_counts(ds["stream"]["y"], ds["scaler"]), ds["scaler"]), ds["stream"]["y"])
    print("\nall sabotage tests caught" if ok else "\nSOME SABOTAGE TESTS NOT CAUGHT")
