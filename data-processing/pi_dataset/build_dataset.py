#!/usr/bin/env python3
"""
build_dataset.py -- run the P&I dataset pipeline end to end and save the result.

Usage (from the repo root):
    python data-processing/pi_dataset/build_dataset.py              # era from config.ERA
    python data-processing/pi_dataset/build_dataset.py --era mv

Steps (numbers match the design doc); a failed check stops the run and names the step to fix:
    2  load tables                 io_mimic
    3  stays table                 cohort        -> check_totals
    4  daily series, triangle, as-of matrix      series
    5  feature table               features      -> check_asof
    6  label, split, scale         windows
    7  samples                     windows       -> check_no_leak
    8  save                        dataset.npz, metadata.json, features.csv, series.png

Output in <repo>/results/pi_dataset/<era>/:
    dataset.npz     X_/y_/origin_/target_day_/label_available_ for "pretrain" and "stream",
                    y_raw_* (labels in counts), all X and y scaled
    metadata.json   settings, channel names, scaler, feature lags, sample counts, check results
    features.csv    one row per slot: date, split, raw features, final P&I, label, as-of P&I by k
    series.png      validate.plot_series
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config
import cohort
import features
import io_mimic
import series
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--era", default=config.ERA, choices=["all", "mv"])
    ap.add_argument("--mimic-dir", default=config.MIMIC_DIR, type=Path)
    ap.add_argument("--out", default=None, type=Path, help="default: results/pi_dataset/<era>")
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

    print("4. Daily series, reporting triangle, as-of matrix...")
    discharge_triangle = series.reporting_triangle(stays[stays["pi"]], max_delay=config.MAX_DELAY)
    if config.DELAY_MODEL == "identification":      # decision 1b: P&I known ID days after admission
        triangle = series.identification_triangle(pi_final, config.IDENTIFICATION_DELAY, config.MAX_DELAY)
    elif config.DELAY_MODEL == "discharge":         # v1: known at discharge coding
        triangle = discharge_triangle
    else:
        raise ValueError(f"unknown DELAY_MODEL {config.DELAY_MODEL!r}")
    print(f"   delay model: {config.DELAY_MODEL} (label delay {D} days)")
    asof = series.asof_matrix(triangle, lookback=L)

    print("5. Feature table...")
    table, feat_meta = features.assemble(feature_columns(stays))
    if not validate.check_asof(asof, pi_final, triangle):
        stop(4, "check_asof")

    print("6. Label, split, scale...")
    label = windows.label_series(triangle, D, config.LABEL_TRUNCATE_AT_DELAY)
    pre_mask, stream_mask = split_masks(config.PRETRAIN_MONTHS, config.STREAM_START_MONTH)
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
    daily["label"] = label
    for k in range(L):
        daily[f"pi_asof_k{k}"] = asof[:, k]
    daily.to_csv(out / "features.csv", index=False)

    validate.plot_series(table, pi_final, label, asof, out / "series.png")

    share_known = (np.cumsum(triangle.sum(axis=0)) / triangle.sum())
    share_dis = (np.cumsum(discharge_triangle.sum(axis=0)) / discharge_triangle.sum())
    meta = {
        "built": date.today().isoformat(),
        "era": a.era,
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
        "checks": {"check_totals": True, "check_asof": True, "check_no_leak": True},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"\nDone: {len(pre['y'])} pre-train + {len(stream['y'])} stream samples, "
          f"X per sample {samples['X'].shape[1:]}, channels {samples['channels']}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
