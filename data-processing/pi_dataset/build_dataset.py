#!/usr/bin/env python3
"""
build_dataset.py -- run the P&I dataset pipeline end to end and save the result.

Usage (from the repo root):
    python data-processing/pi_dataset/build_dataset.py              # era from config.ERA
    python data-processing/pi_dataset/build_dataset.py --era mv

Steps (numbers match the design doc); a failed check stops the run and names the step to fix:
    2  load tables                 io_mimic
    3  stays table                 cohort        -> check_totals
    3b simulated P&I dates (v4)    simulate      -> check_simulation   (config.SIMULATE_PI)
    4  daily series, triangle, as-of matrix      series
    5  feature table               features      -> check_asof
    6  label, split, scale         windows
    7  samples                     windows       -> check_no_leak
    8  save                        dataset.npz, metadata.json, features.csv, series.png
    9  sum targets (config.TARGETS) windows       -> check_target, one dataset folder per target

Output in <repo>/results/pi_dataset/<era>/:
    dataset.npz     X_/y_/origin_/target_day_/label_available_ for "pretrain" and "stream",
                    y_raw_* (labels in counts), all X and y scaled
    metadata.json   settings, channel names, scaler, feature lags, sample counts, check results
    features.csv    one row per slot: date, split, raw features, final P&I, label, as-of P&I by k
                    (v4 adds pi_original, the MIMIC-dated count, and pi_trend, the ILINet trend)
    series.png      validate.plot_series
    simulation.png  validate.plot_simulation (v4 only)

Step 9 writes <era>_<target>/ for each target in config.TARGETS (day1, week, month), in the same
format plus first_day_* and a third set, "gap": windows that straddle Aug -> Sep. Gap samples are
neither pre-trained on nor scored; they keep every origin in the pool, so the KSWIN monitor is the
same for every target, and fine-tuning may use them once their labels arrive.
    --targets day1 week   only these;   --targets none   skip step 9
"""
import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config
import cohort
import features
import io_external
import io_mimic
import series
import simulate
import validate
import windows
from composite_calendar import slot_reference, split_masks

REPO = Path(__file__).resolve().parents[2]


def feature_columns(stays):
    """{name: (values, lag)} for every feature switched on in config (pi_asof handled separately)."""
    builders = {
        "weekday": lambda: features.weekday_onehot(),
        "all_cause": lambda: series.daily_count(stays),
        "census": lambda: series.census_at_noon(stays),
        "temp_normal": lambda: features.temperature_normal(),
        **{name: (lambda c=col: features.daily_stay_mean(*features.stay_values(stays, c))[0])
           for name, col in config.STAY_FEATURES["columns"].items()},
    }
    out = {}
    for name in config.FEATURES_V1:
        if name == "pi_asof":
            continue
        if name not in builders:
            raise NotImplementedError(f"feature {name!r} is switched on in config but has no builder here")
        out[name] = (builders[name](), config.FEATURES[name][0])
    return out


def stop(step, check):
    print(f"\n{check} failed: fix step {step} and rerun.")
    sys.exit(1)



def build_target(name, table, table_s, asof_s, label, triangle, scaler, pre_mask, meta, base_out, out):
    """
    Build, split, scale, validate, and save one sum target. The output follows the base dataset
    layout, and its shared feature table is copied from base_out. Returns {set: n} or None on failure.
    """
    first, last = config.TARGETS[name]
    L, D = config.LOOKBACK, config.LABEL_DELAY
    samples = windows.target_samples(table_s, asof_s, label, first, last, L, D)
    pre, stream = windows.split_by_window(samples, pre_mask)
    used = set(pre["origin"].tolist()) | set(stream["origin"].tolist())
    rows = np.array([o not in used for o in samples["origin"]])
    gap = {k: (v[rows] if k != "channels" else v) for k, v in samples.items()}
    pre, stream, (m_y, s_y) = windows.scale_target(pre, stream, scaler["count"], last - first + 1)
    gap = {**gap, "y_raw": gap["y"], "y": (gap["y"] - m_y) / s_y}
    sets = {"pretrain": pre, "gap": gap, "stream": stream}
    if not validate.check_target(sets, triangle, table, scaler, (m_y, s_y), pre_mask, first, last, L, D):
        return None

    out.mkdir(parents=True, exist_ok=True)
    arrays = {f"{key}_{s}": smp[key] for s, smp in sets.items()
              for key in ("X", "y", "y_raw", "origin", "first_day", "target_day", "label_available")}
    np.savez_compressed(out / "dataset.npz", **arrays)
    shutil.copy(base_out / "features.csv", out / "features.csv")
    sizes = {s: int(len(smp["y"])) for s, smp in sets.items()}
    t_meta = {**meta,
              "horizon": last,
              "target": {"name": name, "first": first, "last": last,
                         "description": f"sum of the daily P&I count over days t+{first}..t+{last}"},
              "scaler": {**meta["scaler"], "target": [m_y, s_y],
                         "note": "count scale applies to pi_asof; target scale (window days x count scale) to y: y_raw = y * sd + mean"},
              "n_samples": sizes,
              "checks": {**meta["checks"], "check_target": True}}
    (out / "metadata.json").write_text(json.dumps(t_meta, indent=2))
    return sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--era", default=config.ERA, choices=["all", "mv"])
    ap.add_argument("--mimic-dir", default=config.MIMIC_DIR, type=Path)
    ap.add_argument("--out", default=None, type=Path, help="default: results/pi_dataset/<era>")
    ap.add_argument("--targets", nargs="+", default=list(config.TARGETS),
                    help=f"sum targets for step 9 (default: all of {list(config.TARGETS)}; 'none' skips)")
    a = ap.parse_args()
    out_root = config.OUT_DIR if config.OUT_DIR.is_absolute() else REPO / config.OUT_DIR
    out = a.out or out_root / a.era
    out.mkdir(parents=True, exist_ok=True)
    L, H, D = config.LOOKBACK, config.HORIZON, config.LABEL_DELAY

    print("2. Loading tables...")
    tables = io_mimic.load_mimic(a.mimic_dir)

    print("3. Building stays...")
    flags = cohort.diagnosis_flags(tables["DIAGNOSES_ICD"], config.PI_CODES_3DIGIT)
    stays = cohort.build_stays(tables, flags, era=a.era, min_age=config.MIN_AGE)
    pi_final = series.daily_count(stays, "pi")
    if not validate.check_totals(stays, pi_final, era=a.era):
        stop(3, "check_totals")

    stays_pi, sim_info, pi_original = stays, None, pi_final    # stays_pi: the dates behind the P&I series
    if config.SIMULATE_PI:
        print("3b. Simulating P&I dates along the ILINet trend...")
        first, last = config.ILINET["seasons"][a.era]
        clim = io_external.ilinet_climatology(io_external.load_ilinet(), seasons=(first, last),
                                              min_seasons=min(5, last - first + 1))
        weekly = io_external.composite_order(clim)["pct_ili"].to_numpy()
        stays_pi, sim_info = simulate.simulate_pi_stays(stays, weekly, seed=config.SIMULATION["seed"])
        if not validate.check_simulation(stays, stays_pi, sim_info):
            stop("3b", "check_simulation")
        if config.SIMULATION["features_follow"] and not validate.check_simulated_features(stays, stays_pi):
            stop("3b", "check_simulated_features")
        pi_final = series.daily_count(stays_pi, "pi")
    stays_feat = stays_pi if config.SIMULATION["features_follow"] else stays

    print("4. Daily series, reporting triangle, as-of matrix...")
    discharge_triangle = series.reporting_triangle(stays_pi[stays_pi["pi"]], max_delay=config.MAX_DELAY)
    if config.DELAY_MODEL == "identification":      # decision 1b: P&I known ID days after admission
        triangle = series.identification_triangle(pi_final, config.IDENTIFICATION_DELAY, config.MAX_DELAY)
    elif config.DELAY_MODEL == "discharge":         # v1: known at discharge coding
        triangle = discharge_triangle
    else:
        raise ValueError(f"unknown DELAY_MODEL {config.DELAY_MODEL!r}")
    print(f"   delay model: {config.DELAY_MODEL} (label delay {D} days)")
    asof = series.asof_matrix(triangle, lookback=L)

    print("5. Feature table...")
    raw_columns = feature_columns(stays_feat)
    table, feat_meta = features.assemble(raw_columns)
    pre_mask, stream_mask = split_masks(config.PRETRAIN_MONTHS, config.STREAM_START_MONTH)
    for name in config.STAY_FEATURES["columns"]:     # lag rows before the first known value: summer mean
        if name in table:
            table[name] = features.fill_leading(table[name].to_numpy(float), pre_mask)
    if not validate.check_feature_lags(table, raw_columns, pre_mask, stays_feat):
        stop(5, "check_feature_lags")
    if not validate.check_asof(asof, pi_final, triangle):
        stop(4, "check_asof")

    print("6. Label, split, scale...")
    label = windows.label_series(triangle, D, config.LABEL_TRUNCATE_AT_DELAY)
    scale_cols = feat_meta.loc[feat_meta["feature"] != "weekday", "column"].tolist()
    scaler = windows.fit_scaler(table, label, pre_mask, scale_cols)
    if "temp_normal" in scaler["features"] and config.TEMPERATURE["scale_on"] == "full_year":
        v = table["temp_normal"].to_numpy(float)       # climatology: known in advance, not stream data
        scaler["features"]["temp_normal"] = (float(v.mean()), float(v.std()))
    table_s, asof_s, label_s = windows.apply_scaler(table, asof, label, scaler)

    print("7. Samples...")
    samples = windows.make_samples(table_s, asof_s, label_s, L, H, D)
    pre, stream = windows.split_samples(samples, pre_mask)
    if not validate.check_no_leak(pre, stream, triangle, table, scaler, pre_mask, L, H, D):
        stop(7, "check_no_leak")

    print("8. Saving...")
    m_c, s_c = scaler["count"]
    arrays = {}
    for name, smp in (("pretrain", pre), ("stream", stream)):
        for key in ("X", "y", "origin", "target_day", "label_available"):
            arrays[f"{key}_{name}"] = smp[key]
        arrays[f"y_raw_{name}"] = smp["y"] * s_c + m_c
    np.savez_compressed(out / "dataset.npz", **arrays)

    ref = slot_reference()
    daily = pd.DataFrame({"slot": ref["slot"], "date": ref["date"].dt.strftime("%m-%d"), "month": ref["month"],
                          "split": np.where(pre_mask, "pretrain", "stream")})
    daily = pd.concat([daily, table.reset_index(drop=True)], axis=1)
    daily["pi_final"] = pi_final
    if sim_info is not None:
        daily["pi_original"] = pi_original
        daily["pi_trend"] = sim_info["trend"]
    daily["label"] = label
    for k in range(L):
        daily[f"pi_asof_k{k}"] = asof[:, k]
    daily.to_csv(out / "features.csv", index=False)

    validate.plot_series(table, pi_final, label, asof, out / "series.png")
    if sim_info is not None:
        validate.plot_simulation(pi_original, pi_final, sim_info, out / "simulation.png")

    share_known = (np.cumsum(triangle.sum(axis=0)) / triangle.sum())
    share_dis = (np.cumsum(discharge_triangle.sum(axis=0)) / discharge_triangle.sum())
    meta = {
        "built": date.today().isoformat(),
        "dataset_version": config.DATASET_VERSION,
        "stay_features": {name: {"source_column": col, "csv": str(config.STAY_FEATURES["csv"].relative_to(REPO)),
                                 "lag": config.FEATURES[name][0]}
                          for name, col in config.STAY_FEATURES["columns"].items() if name in config.FEATURES_V1},
        "era": a.era,
        "simulation": None if sim_info is None else {
            "rule": "P&I stays re-dated within season x weekday, probability ~ k(d) * (a + b * %ILI(d))",
            "a": sim_info["a"], "b": sim_info["b"], "seed": sim_info["seed"],
            "k_range": [float(sim_info["k"].min()), float(sim_info["k"].max())],
            "season_totals": sim_info["totals"].tolist(), "seasons": [list(m) for m in config.SIMULATION["seasons"]],
            "ilinet": {"region": config.ILINET["region"], "seasons": list(config.ILINET["seasons"][a.era]),
                       "stat": config.ILINET["stat"], "keep_2009": config.ILINET["keep_2009"],
                       "value": config.ILINET["value"]},
            "share_moved": float((stays_pi["admit_slot"] != stays_pi["admit_slot_orig"])[stays_pi["pi"]].mean()),
            "features_follow": config.SIMULATION["features_follow"],
        },
        "lookback": L, "horizon": H, "label_delay": D,
        "delay_model": config.DELAY_MODEL,
        "identification_delay": config.IDENTIFICATION_DELAY if config.DELAY_MODEL == "identification" else None,
        "temperature_scale_on": config.TEMPERATURE["scale_on"] if "temp_normal" in config.FEATURES_V1 else None,
        "label_truncated_at_delay": config.LABEL_TRUNCATE_AT_DELAY,
        "delay_applies_to_pretrain": config.DELAY_APPLIES_TO_PRETRAIN,
        "max_delay": config.MAX_DELAY,
        "channels": samples["channels"],
        "x_layout": "X[sample, timestep, channel]; timestep 0 = day origin-L+1 (oldest), L-1 = origin",
        "scaler": {"count": [float(m_c), float(s_c)],
                   "features": {c: [float(m), float(s)] for c, (m, s) in scaler["features"].items()},
                   "note": "count scale applies to pi_asof and y; count = scaled * sd + mean"},
        "features": [{**r, "lag": (None if pd.isna(r["lag"]) else r["lag"])}
                     for r in json.loads(feat_meta.to_json(orient="records"))],
        "pi_asof_lag": "triangle (as known on the origin day)",
        "n_samples": {"pretrain": int(len(pre["y"])), "stream": int(len(stream["y"]))},
        "n_stays": int(len(stays)), "pi_share": float(stays["pi"].mean()),
        "label_share_of_final": float(label.sum() / pi_final.sum()),
        "share_known_by_delay": {str(d): round(float(share_known[d]), 4) for d in (0, 7, 14, 21, 30, 45, 60)},
        "discharge_share_known_by_delay": {str(d): round(float(share_dis[d]), 4) for d in (0, 7, 14, 21, 30, 45, 60)},
        "checks": {"check_totals": True, "check_feature_lags": True, "check_asof": True, "check_no_leak": True,
                   **({"check_simulation": True} if sim_info is not None else {}),
                   **({"check_simulated_features": True} if sim_info is not None and config.SIMULATION["features_follow"] else {})},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    targets = [] if a.targets == ["none"] else a.targets
    if targets:
        print("9. Sum targets...")
    for name in targets:
        if name not in config.TARGETS:
            raise SystemExit(f"unknown target {name!r}; config.TARGETS has {list(config.TARGETS)}")
        t_out = out.parent / f"{out.name}_{name}"
        sizes = build_target(name, table, table_s, asof_s, label, triangle, scaler, pre_mask, meta, out, t_out)
        if sizes is None:
            stop(9, f"check_target ({name})")
        print(f"   {name}: {sizes['pretrain']} pre-train + {sizes['gap']} gap + {sizes['stream']} stream -> {t_out}")

    print(f"\nDone: {len(pre['y'])} pre-train + {len(stream['y'])} stream samples, "
          f"X per sample {samples['X'].shape[1:]}, channels {samples['channels']}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
