#!/usr/bin/env python3
"""
Seasonal covariate-shift and stream-order checks for the MIMIC-III flu-season drift paper.

Runs on the per-subject folders written by mimic3-benchmarks (the `root/` directory produced by
extract_subjects.py + extract_episodes_from_subjects.py; flat, or already split into root/train
and root/test). Nothing in the benchmark output is modified.

Concern 1 - does P(X) actually change between summer (Jun-Aug) and winter (Dec-Feb)?
  * per-feature two-sample KS test + standardized mean difference (SMD), BH-corrected
  * the same SMD inside CareVue-era and MetaVision-era stays separately (era confound check)
  * multivariate check: a summer-vs-winter "domain classifier" AUC compared with a
    label-permutation null (AUC ~0.5 means the inputs carry no season signal)
  * monthly median / IQR plot for the primary flu-sensitive features
  * case-mix context by month: n stays, MetaVision share, mortality, P&I share

Concern 2 - does the unknown cross-patient ordering inside the composite year matter?
  (--stream-check, needs `pip install river`)
  * KSWIN over the season-ordered stream, repeated with random shuffles WITHIN each composite
    week (the order inside a week is not real information after date shifting)
  * negative control: fully shuffled stream (seasonality destroyed)
  If alarms concentrate in winter for the ordered stream, barely vary across within-week
  shuffles, and disappear in the fully shuffled stream, then the detections come from the
  seasonal signal and not from the arbitrary within-week ordering.

Usage
  python seasonal_drift_checks.py /path/to/mimic3-benchmarks/data/root --out results \
      [--cohort both] [--labs pi] [--stream-check] [--workers 8]
  python seasonal_drift_checks.py /path/to/root --out results --reuse --compare-pi
      (P&I vs non-P&I comparison + amplification curve only; reuses stay_features.csv)

Outputs (in --out)
  stay_features.csv        one row per eligible ICU stay (features + metadata)
  season_tests_<cohort>.csv per-feature summer vs winter statistics
  domain_classifier.csv    AUC vs permutation null per cohort
  case_mix_by_month.csv    monthly context table
  monthly_features_pi.png  monthly medians of primary features (P&I cohort)
  kswin_stream_check.csv / .png   (with --stream-check)
  summary.md               the headline numbers in one place
  With --compare-pi: pi_comparison.md, pi_vs_nonpi_tests.csv, amplification_curve.csv,
                     amplification_smd_by_feature.csv
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------
SUMMER = {6, 7, 8}
WINTER = {12, 1, 2}

# Pneumonia & influenza (CDC "P&I"-style) + acute bronchitis/bronchiolitis, ICD-9 3-digit prefixes.
PI_PREFIXES = {"480", "481", "482", "483", "484", "485", "486", "487", "488", "466"}

# Benchmark time-series channels (already cleaned/unit-harmonized by mimic3-benchmarks).
VITALS = [
    "Heart Rate", "Respiratory rate", "Oxygen saturation", "Temperature",
    "Fraction inspired oxygen", "Mean blood pressure", "Systolic blood pressure",
    "Diastolic blood pressure", "Glucose", "pH",
]

# Blood labs read straight from LABEVENTS rows in each subject's events.csv.
# ITEMIDs are the blood-specimen entries in mimic3-benchmarks' itemid_to_variable_map.csv
# (status 'verify' there, so the benchmark currently drops them). Check against D_LABITEMS.
LAB_ITEMS = {
    51300: "WBC", 51301: "WBC",
    51244: "Lymphocytes %",
    51256: "Neutrophils %",
    51265: "Platelets",
    50813: "Lactate",
}

# Physiologically plausible ranges; values outside are treated as entry errors.
RANGES = {
    "Heart Rate": (0, 300), "Respiratory rate": (0, 100), "Oxygen saturation": (0, 100),
    "Temperature": (25, 45), "Fraction inspired oxygen": (0.21, 1.0),
    "Mean blood pressure": (0, 300), "Systolic blood pressure": (0, 300),
    "Diastolic blood pressure": (0, 250), "Glucose": (0, 2000), "pH": (6.5, 8.0),
    "WBC": (0, 500), "Lymphocytes %": (0, 100), "Neutrophils %": (0, 100),
    "Platelets": (0, 2000), "Lactate": (0, 30),
}

# The flu-sensitive summaries used for the plot, the stream check and the headline summary.
PRIMARY = [
    "Temperature__max", "Oxygen saturation__min", "Respiratory rate__max", "Heart Rate__mean",
    "Fraction inspired oxygen__max", "WBC__max", "Lymphocytes %__min", "Neutrophils %__max",
    "Platelets__min", "Lactate__max",
]

SERIES_1 = "#2a78d6"   # blue
SERIES_2 = "#eb6834"   # orange
INK = "#3d3d3a"
MUTED = "#8a8a85"


# --------------------------------------------------------------------------------------------
# Per-subject extraction
# --------------------------------------------------------------------------------------------
def find_subject_dirs(root):
    """Subject folders are numeric dirs containing stays.csv, at root/ or one level below."""
    out = []
    for entry in os.scandir(root):
        if not entry.is_dir():
            continue
        if entry.name.isdigit():
            if os.path.exists(os.path.join(entry.path, "stays.csv")):
                out.append(entry.path)
        else:  # e.g. root/train, root/test
            for sub in os.scandir(entry.path):
                if sub.is_dir() and sub.name.isdigit() and os.path.exists(os.path.join(sub.path, "stays.csv")):
                    out.append(sub.path)
    return sorted(out)


def _summaries(values, name):
    lo, hi = RANGES.get(name, (-np.inf, np.inf))
    v = values[(values >= lo) & (values <= hi)]
    if v.size == 0:
        return {f"{name}__mean": np.nan, f"{name}__min": np.nan, f"{name}__max": np.nan,
                f"{name}__n": 0}
    return {f"{name}__mean": float(v.mean()), f"{name}__min": float(v.min()),
            f"{name}__max": float(v.max()), f"{name}__n": int(v.size)}


def process_subject(args):
    subject_dir, hours, min_los_hours, read_labs_for = args
    rows = []
    try:
        stays = pd.read_csv(os.path.join(subject_dir, "stays.csv"))
        stays["INTIME"] = pd.to_datetime(stays["INTIME"])
        stays["OUTTIME"] = pd.to_datetime(stays["OUTTIME"])
        # Same order the benchmark uses to number episode{i+1}.
        stays = stays.sort_values(["INTIME", "OUTTIME"]).reset_index(drop=True)

        dx_path = os.path.join(subject_dir, "diagnoses.csv")
        pi_hadm = set()
        if os.path.exists(dx_path):
            dx = pd.read_csv(dx_path, dtype={"ICD9_CODE": str})
            dx = dx[dx["ICD9_CODE"].notna()]
            pi_hadm = set(dx.loc[dx["ICD9_CODE"].str[:3].isin(PI_PREFIXES), "HADM_ID"].astype(int))

        labs = None
        for i, s in stays.iterrows():
            los_h = (s["OUTTIME"] - s["INTIME"]).total_seconds() / 3600.0
            if los_h < min_los_hours:
                continue
            ts_path = os.path.join(subject_dir, f"episode{i + 1}_timeseries.csv")
            if not os.path.exists(ts_path):
                continue
            ts = pd.read_csv(ts_path)
            ts = ts[(ts["Hours"] >= -1e-6) & (ts["Hours"] <= hours + 1e-6)]
            if ts.empty:
                continue  # the benchmark's IHM task drops these too

            is_pi = int(s["HADM_ID"]) in pi_hadm
            row = {
                "subject_id": int(s["SUBJECT_ID"]), "hadm_id": int(s["HADM_ID"]),
                "icustay_id": int(s["ICUSTAY_ID"]), "intime": s["INTIME"],
                "month": int(s["INTIME"].month), "dbsource": s.get("DBSOURCE", np.nan),
                "age": s.get("AGE", np.nan), "gender": s.get("GENDER", np.nan),
                "mortality": s.get("MORTALITY", np.nan), "admit_dx": s.get("DIAGNOSIS", np.nan),
                "pi": int(is_pi),
            }
            for name in VITALS:
                vals = pd.to_numeric(ts[name], errors="coerce").dropna().to_numpy() if name in ts else np.array([])
                row.update(_summaries(vals, name))

            want_labs = read_labs_for == "all" or (read_labs_for == "pi" and is_pi)
            if want_labs:
                if labs is None:
                    labs = _read_labs(subject_dir)
                t0, t1 = s["INTIME"], s["INTIME"] + pd.Timedelta(hours=hours)
                sel = labs[(labs["HADM_ID"] == int(s["HADM_ID"])) &
                           (labs["CHARTTIME"] >= t0) & (labs["CHARTTIME"] <= t1)]
                for name in sorted(set(LAB_ITEMS.values())):
                    row.update(_summaries(sel.loc[sel["lab"] == name, "value"].to_numpy(), name))
            rows.append(row)
    except Exception as e:  # keep going; report at the end
        sys.stderr.write(f"[skip] {subject_dir}: {e}\n")
    return rows


def _read_labs(subject_dir):
    ev_path = os.path.join(subject_dir, "events.csv")
    empty = pd.DataFrame(columns=["HADM_ID", "CHARTTIME", "lab", "value"])
    if not os.path.exists(ev_path):
        return empty
    parts = []
    for chunk in pd.read_csv(ev_path, usecols=["HADM_ID", "CHARTTIME", "ITEMID", "VALUE"],
                             chunksize=500_000, low_memory=False):
        chunk = chunk[chunk["ITEMID"].isin(LAB_ITEMS.keys())]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        return empty
    ev = pd.concat(parts)
    ev = ev[ev["HADM_ID"].notna()]
    ev["HADM_ID"] = ev["HADM_ID"].astype(int)
    ev["CHARTTIME"] = pd.to_datetime(ev["CHARTTIME"])
    ev["lab"] = ev["ITEMID"].map(LAB_ITEMS)
    ev["value"] = pd.to_numeric(ev["VALUE"], errors="coerce")
    return ev.dropna(subset=["value"])[["HADM_ID", "CHARTTIME", "lab", "value"]]


# --------------------------------------------------------------------------------------------
# Concern 1: summer vs winter
# --------------------------------------------------------------------------------------------
def feature_columns(df):
    return [c for c in df.columns if "__" in c and not c.endswith("__n")]


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def smd(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return np.nan if pooled == 0 else (b.mean() - a.mean()) / pooled


def two_group_tests(s, w, a_name, b_name, min_n=20):
    """Per-feature comparison of group a (s) vs group b (w). SMD is b minus a."""
    from scipy.stats import ks_2samp
    smd_col = f"smd_{b_name}_minus_{a_name}"
    rows = []
    for c in feature_columns(s):
        a, b = s[c].to_numpy(float), w[c].to_numpy(float)
        a_ok, b_ok = a[~np.isnan(a)], b[~np.isnan(b)]
        row = {"feature": c, f"n_{a_name}": len(a_ok), f"n_{b_name}": len(b_ok),
               f"measured_{a_name}": len(a_ok) / max(len(a), 1),
               f"measured_{b_name}": len(b_ok) / max(len(b), 1)}
        if len(a_ok) >= min_n and len(b_ok) >= min_n:
            ks = ks_2samp(a_ok, b_ok)
            row.update({
                f"median_{a_name}": np.median(a_ok), f"median_{b_name}": np.median(b_ok),
                smd_col: smd(a, b), "ks_D": ks.statistic, "ks_p": ks.pvalue,
            })
            for era in ["carevue", "metavision"]:
                se, we = s[s["dbsource"] == era][c].to_numpy(float), w[w["dbsource"] == era][c].to_numpy(float)
                row[f"smd_{era}"] = smd(se, we) if (np.sum(~np.isnan(se)) >= min_n and np.sum(~np.isnan(we)) >= min_n) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if "ks_p" in out:
        out["ks_p_bh"] = bh_adjust(out["ks_p"])
        out["flag_meaningful"] = (out["ks_p_bh"] < 0.05) & (out[smd_col].abs() >= 0.1)
        out = out.reindex(out[smd_col].abs().sort_values(ascending=False).index)
    return out


def season_tests(df, min_n=20):
    return two_group_tests(df[df["season"] == "summer"], df[df["season"] == "winter"],
                           "summer", "winter", min_n)


def kswin_stat_needed(effect, alpha=0.005, n_features=7):
    """Approximate KSWIN stat_size at which a normal mean shift of `effect` SD is detected ~50% of the time."""
    from scipy.stats import norm
    if not np.isfinite(effect) or abs(effect) < 1e-6:
        return np.inf
    c = np.sqrt(-np.log(alpha / n_features / 2) / 2)
    d = 2 * norm.cdf(abs(effect) / 2) - 1
    return int(np.ceil(2 * (c / d) ** 2))


def compare_pi(df, out_dir, n_perm, levels, seed=0, n_rep=3):
    """P&I vs non-P&I separability, and how large an amplified winter shift would be.

    Amplification is done by UNDERSAMPLING non-P&I winter stays (no duplicated stays), so the
    winter P&I share reaches each target level while every remaining record is a real, untouched stay.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    lab_names = set(LAB_ITEMS.values())
    lab_cols = [c for c in df.columns if c.split("__")[0] in lab_names]
    has_labs_all = bool(lab_cols) and bool(df.loc[df["pi"] == 0, lab_cols].notna().any().any())
    if not has_labs_all:  # labs only exist for P&I stays; comparing on them would be meaningless
        df = df.drop(columns=[c for c in df.columns if c.split("__")[0] in lab_names])

    lines = ["# P&I vs non-P&I comparison and amplification curve", "",
             f"Features: {'vitals and labs' if has_labs_all else 'vitals only (labs were read for P&I stays only; rerun with --labs all to include them)'}.", ""]

    # 1) How different are P&I stays from other ICU stays?
    t = two_group_tests(df[df["pi"] == 0], df[df["pi"] == 1], "nonpi", "pi")
    t.to_csv(os.path.join(out_dir, "pi_vs_nonpi_tests.csv"), index=False)
    dc = domain_classifier(df.assign(season=np.where(df["pi"] == 1, "winter", "summer")), n_perm, seed)
    m_pi, m_non = df.loc[df["pi"] == 1, "mortality"].mean(), df.loc[df["pi"] == 0, "mortality"].mean()
    lines += ["## P&I vs non-P&I (all months)", "",
              f"- Stays: P&I {int(df['pi'].sum())}, non-P&I {int((df['pi'] == 0).sum())}",
              f"- Mortality: P&I {m_pi:.3f} vs non-P&I {m_non:.3f}",
              f"- Classifier AUC P&I vs non-P&I: {dc['auc']:.3f} (permutation null mean {dc['null_mean']:.3f}, "
              f"95th pct {dc['null_95']:.3f}, p = {dc['p_perm']:.3f})",
              f"- Features with BH p < 0.05 and |SMD| >= 0.1: {int(t['flag_meaningful'].sum())} of {t['ks_p'].notna().sum()}",
              "", "| feature | median non-P&I | median P&I | SMD | SMD CareVue | SMD MetaVision |",
              "|---|---|---|---|---|---|"]
    for _, r in t.dropna(subset=["smd_pi_minus_nonpi"]).head(10).iterrows():
        lines.append(f"| {r['feature']} | {r['median_nonpi']:.3g} | {r['median_pi']:.3g} | {r['smd_pi_minus_nonpi']:+.3f} | "
                     f"{r.get('smd_carevue', np.nan):+.3f} | {r.get('smd_metavision', np.nan):+.3f} |")
    lines.append("")

    # 2) Amplification curve: summer (natural mix) vs winter with the P&I share pushed to each level
    summer = df[df["season"] == "summer"]
    winter = df[df["season"] == "winter"]
    w_pi, w_non = winter[winter["pi"] == 1], winter[winter["pi"] == 0]
    nat_s = summer["pi"].mean()
    nat_w = winter["pi"].mean()
    feats = [c for c in feature_columns(df) if df[c].notna().mean() >= 0.2]
    rng = np.random.default_rng(seed)
    rows, smd_rows = [], []
    for level in [nat_w] + [l for l in levels if l > nat_w + 1e-9]:
        n_non = int(round(len(w_pi) * (1 - level) / level)) if level < 1 else 0
        n_non = min(n_non, len(w_non))
        aucs, top = [], {}
        for rep in range(n_rep):
            keep = w_non.sample(n=n_non, random_state=int(rng.integers(1e9))) if n_non < len(w_non) else w_non
            wa = pd.concat([w_pi, keep])
            d = pd.concat([summer.assign(_y=0), wa.assign(_y=1)])
            X, y = d[feats].to_numpy(float), d["_y"].to_numpy(int)
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed + rep)
            cv = StratifiedKFold(5, shuffle=True, random_state=seed + rep)
            p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, p))
            for f in feats:
                top.setdefault(f, []).append(smd(summer[f].to_numpy(float), wa[f].to_numpy(float)))
        mean_smd = {f: float(np.nanmean(v)) for f, v in top.items()}
        best = max(mean_smd, key=lambda f: abs(mean_smd[f]) if np.isfinite(mean_smd[f]) else -1)
        for f, v in mean_smd.items():
            smd_rows.append({"winter_pi_share": round(level, 3), "feature": f, "smd_winter_minus_summer": v})
        rows.append({
            "winter_pi_share": round(level, 3), "natural": level == nat_w,
            "winter_stays_kept": len(w_pi) + n_non, "winter_stays_dropped": len(w_non) - n_non,
            "winter_mortality": (w_pi["mortality"].sum() + n_non * w_non["mortality"].mean()) / (len(w_pi) + n_non),
            "auc_summer_vs_winter": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "top_feature": best, "top_smd": mean_smd[best],
            "kswin_stat_needed_top_feature": kswin_stat_needed(mean_smd[best]),
        })
    curve = pd.DataFrame(rows)
    curve.to_csv(os.path.join(out_dir, "amplification_curve.csv"), index=False)
    pd.DataFrame(smd_rows).to_csv(os.path.join(out_dir, "amplification_smd_by_feature.csv"), index=False)

    lines += ["## Amplification curve (winter non-P&I stays undersampled; summer left at its natural mix)", "",
              f"- Natural P&I share: summer {nat_s:.3f}, winter {nat_w:.3f}. Summer mortality {summer['mortality'].mean():.3f}.",
              f"- AUC averaged over {n_rep} random undersamples; KSWIN stat size is the approximate size at which the "
              "top feature's shift is caught about half the time (alpha 0.005 split over 7 features).", "",
              "| winter P&I share | winter stays kept | winter mortality | AUC summer vs winter | top feature | top SMD | KSWIN stat size needed |",
              "|---|---|---|---|---|---|---|"]
    for _, r in curve.iterrows():
        tag = " (natural)" if r["natural"] else ""
        lines.append(f"| {r['winter_pi_share']:.2f}{tag} | {r['winter_stays_kept']} | {r['winter_mortality']:.3f} | "
                     f"{r['auc_summer_vs_winter']:.3f} ± {r['auc_sd']:.3f} | {r['top_feature']} | {r['top_smd']:+.3f} | "
                     f"{r['kswin_stat_needed_top_feature']} |")
    lines.append("")
    with open(os.path.join(out_dir, "pi_comparison.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


def domain_classifier(df, n_perm, seed=0):
    """5-fold CV AUC for predicting winter vs summer from the input features."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    d = df[df["season"].isin(["summer", "winter"])]
    cols = [c for c in feature_columns(d) if d[c].notna().mean() >= 0.2]
    X = d[cols].to_numpy(float)
    y = (d["season"] == "winter").to_numpy(int)
    if y.sum() < 20 or (1 - y).sum() < 20:
        return {"auc": np.nan, "null_mean": np.nan, "null_95": np.nan, "p_perm": np.nan,
                "n": len(y), "n_features": len(cols)}

    def cv_auc(labels, rs):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=rs)
        cv = StratifiedKFold(5, shuffle=True, random_state=rs)
        p = cross_val_predict(clf, X, labels, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(labels, p)

    rng = np.random.default_rng(seed)
    obs = cv_auc(y, seed)
    null = np.array([cv_auc(rng.permutation(y), seed + k + 1) for k in range(n_perm)])
    return {"auc": obs, "null_mean": null.mean(), "null_95": np.percentile(null, 95),
            "p_perm": (1 + np.sum(null >= obs)) / (n_perm + 1), "n": len(y), "n_features": len(cols)}


# --------------------------------------------------------------------------------------------
# Concern 2: stream order
# --------------------------------------------------------------------------------------------
def composite_position(intime):
    """Days since June 1 of the (shifted) year, so the composite stream runs Jun -> May."""
    t = pd.DatetimeIndex(intime)
    start = pd.to_datetime((t.year - (t.month < 6)).astype(str) + "-06-01")
    return (t - start).total_seconds().to_numpy() / 86400.0


def kswin_stream_check(df, feats, n_shuffles, alpha, window, stat, seed=0):
    from river.drift import KSWIN

    d = df.copy()
    d["pos"] = composite_position(d["intime"])
    d["week"] = (d["pos"] // 7).astype(int)
    d = d.sort_values("pos").reset_index(drop=True)
    a = alpha / max(len(feats), 1)  # Bonferroni across features
    rng = np.random.default_rng(seed)
    month_order = [6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]

    def run(order, rs):
        alarms = []
        dd = d.loc[order]
        for f in feats:
            x = dd[[f, "month"]].dropna()
            det = KSWIN(alpha=a, window_size=window, stat_size=stat, seed=rs)
            for val, m in zip(x[f].to_numpy(), x["month"].to_numpy()):
                det.update(val)
                if det.drift_detected:
                    alarms.append(m)
        counts = pd.Series(alarms, dtype=int).value_counts()
        return np.array([counts.get(m, 0) for m in month_order])

    within, full = [], []
    for k in range(n_shuffles):
        # (a) keep composite-week order, shuffle stays inside each week
        keys = rng.random(len(d))
        within_order = d.assign(_k=keys).sort_values(["week", "_k"]).index
        within.append(run(within_order, seed + k))
        # (b) negative control: destroy seasonality entirely
        full.append(run(rng.permutation(d.index), seed + k))
    within, full = np.array(within), np.array(full)
    res = pd.DataFrame({
        "month": month_order,
        "alarms_ordered_mean": within.mean(0), "alarms_ordered_sd": within.std(0),
        "alarms_shuffled_mean": full.mean(0), "alarms_shuffled_sd": full.std(0),
    })
    density = len(d) / 365.0
    return res, density


# --------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------
def _style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_monthly(df, feats, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    month_order = [6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]
    labels = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    feats = [f for f in feats if f in df and df[f].notna().sum() > 0]
    if not feats:
        return
    ncol = 5
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow), squeeze=False)
    x = np.arange(12)
    for ax, f in zip(axes.flat, feats):
        g = df.groupby("month")[f]
        med = g.median().reindex(month_order)
        q1 = g.quantile(0.25).reindex(month_order)
        q3 = g.quantile(0.75).reindex(month_order)
        ax.axvspan(5.5, 8.5, color="#f1f0eb", zorder=0)  # Dec-Feb
        ax.fill_between(x, q1, q3, color=SERIES_1, alpha=0.15, linewidth=0)
        ax.plot(x, med, color=SERIES_1, linewidth=2, marker="o", markersize=4)
        ax.set_title(f.replace("__", " (") + ")", fontsize=9, color=INK, loc="left")
        ax.set_xticks(x[::2])
        ax.set_xticklabels(labels[::2])
        _style(ax)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    fig.suptitle("Monthly median and IQR, first 48 h (shaded: Dec-Feb)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stream(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for col, color, name in [("alarms_ordered", SERIES_1, "Season-ordered (within-week shuffles)"),
                             ("alarms_shuffled", SERIES_2, "Fully shuffled (negative control)")]:
        m, sd = res[f"{col}_mean"].to_numpy(), res[f"{col}_sd"].to_numpy()
        ax.fill_between(x, np.maximum(m - sd, 0), m + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2, marker="o", markersize=4, label=name)
    ax.axvspan(5.5, 8.5, color="#f1f0eb", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("KSWIN alarms (mean ± sd)", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="mimic3-benchmarks per-subject root (contains <subject_id>/ or train/ and test/)")
    ap.add_argument("--out", default="seasonal_drift_results")
    ap.add_argument("--cohort", choices=["pi", "all", "both"], default="both",
                    help="P&I cohort, all eligible ICU stays, or both (default)")
    ap.add_argument("--labs", choices=["pi", "all", "none"], default="pi",
                    help="read LABEVENTS for P&I stays only (fast, default), all stays, or none")
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--min-los-hours", type=float, default=48)
    ap.add_argument("--n-perm", type=int, default=30, help="permutations for the domain-classifier null")
    ap.add_argument("--stream-check", action="store_true", help="run the KSWIN ordering check (needs river)")
    ap.add_argument("--n-shuffles", type=int, default=20)
    ap.add_argument("--kswin-alpha", type=float, default=0.005)
    ap.add_argument("--kswin-window", type=int, default=100)
    ap.add_argument("--kswin-stat", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-subjects", type=int, default=None, help="for a quick trial run")
    ap.add_argument("--reuse", action="store_true", help="reuse <out>/stay_features.csv if present")
    ap.add_argument("--compare-pi", action="store_true",
                    help="run ONLY the P&I vs non-P&I comparison and amplification curve (writes pi_comparison.md)")
    ap.add_argument("--amplify-levels", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
                    help="target winter P&I shares for the amplification curve")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    feat_path = os.path.join(args.out, "stay_features.csv")
    if args.reuse and os.path.exists(feat_path):
        df = pd.read_csv(feat_path, parse_dates=["intime"])
    else:
        subjects = find_subject_dirs(args.root)
        if args.max_subjects:
            subjects = subjects[: args.max_subjects]
        print(f"{len(subjects)} subject folders found")
        jobs = [(s, args.hours, args.min_los_hours, args.labs) for s in subjects]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(process_subject, jobs, chunksize=64)):
                rows.extend(r)
                if (i + 1) % 2000 == 0:
                    print(f"  {i + 1}/{len(jobs)} subjects")
        df = pd.DataFrame(rows)
        df.to_csv(feat_path, index=False)
    df["season"] = np.select([df["month"].isin(SUMMER), df["month"].isin(WINTER)], ["summer", "winter"], "other")
    print(f"{len(df)} eligible stays ({int(df['pi'].sum())} P&I)")
    if args.compare_pi:
        compare_pi(df, args.out, min(args.n_perm, 10), args.amplify_levels)
        return

    lab_names = set(LAB_ITEMS.values())
    all_cohort = df
    if args.labs == "pi":
        # Labs exist only for P&I stays here, so in the all-stays comparison their presence would
        # just encode P&I membership. Compare the all-stays cohort on vitals only.
        all_cohort = df.drop(columns=[c for c in df.columns if c.split("__")[0] in lab_names])
    cohorts = {"pi": df[df["pi"] == 1], "all": all_cohort}
    if args.cohort != "both":
        cohorts = {args.cohort: cohorts[args.cohort]}

    lines = ["# Seasonal drift checks", "",
             f"Eligible stays: {len(df)} (P&I: {int(df['pi'].sum())}); window: first {args.hours:g} h; "
             f"min ICU stay: {args.min_los_hours:g} h; labs read for: {args.labs}.", ""]

    # Case mix by month
    cm = df.groupby("month").agg(n=("icustay_id", "size"), mortality=("mortality", "mean"),
                                 pi_share=("pi", "mean"),
                                 metavision_share=("dbsource", lambda s: (s == "metavision").mean()))
    cm.to_csv(os.path.join(args.out, "case_mix_by_month.csv"))

    dc_rows = []
    for name, d in cohorts.items():
        t = season_tests(d)
        t.to_csv(os.path.join(args.out, f"season_tests_{name}.csv"), index=False)
        dc = domain_classifier(d, args.n_perm)
        dc_rows.append({"cohort": name, **dc})

        s, w = d[d["season"] == "summer"], d[d["season"] == "winter"]
        lines += [f"## Cohort: {'P&I' if name == 'pi' else 'all eligible ICU stays'}", "",
                  f"- Summer stays: {len(s)}, winter stays: {len(w)}",
                  f"- Mortality summer {s['mortality'].mean():.3f} vs winter {w['mortality'].mean():.3f}",
                  f"- MetaVision share summer {(s['dbsource'] == 'metavision').mean():.2f} vs winter "
                  f"{(w['dbsource'] == 'metavision').mean():.2f} (should be similar; otherwise era confounds season)",
                  f"- Median age summer {s['age'].median():.1f} vs winter {w['age'].median():.1f}",
                  f"- Domain classifier AUC {dc['auc']:.3f} (permutation null mean {dc['null_mean']:.3f}, "
                  f"95th pct {dc['null_95']:.3f}, p = {dc['p_perm']:.3f}, {dc['n_features']} features)"]
        if "flag_meaningful" in t:
            n_flag = int(t["flag_meaningful"].sum())
            lines.append(f"- Features with BH-adjusted p < 0.05 AND |SMD| >= 0.1: {n_flag} of {t['ks_p'].notna().sum()}")
            top = t.dropna(subset=["smd_winter_minus_summer"]).head(8)
            lines += ["", "| feature | median summer | median winter | SMD | SMD CareVue | SMD MetaVision | BH p |",
                      "|---|---|---|---|---|---|---|"]
            for _, r in top.iterrows():
                lines.append(f"| {r['feature']} | {r['median_summer']:.3g} | {r['median_winter']:.3g} | "
                             f"{r['smd_winter_minus_summer']:+.3f} | {r.get('smd_carevue', np.nan):+.3f} | "
                             f"{r.get('smd_metavision', np.nan):+.3f} | {r['ks_p_bh']:.2g} |")
        lines.append("")
    pd.DataFrame(dc_rows).to_csv(os.path.join(args.out, "domain_classifier.csv"), index=False)

    plot_cohort = cohorts.get("pi", next(iter(cohorts.values())))
    plot_monthly(plot_cohort, PRIMARY, os.path.join(args.out, "monthly_features_pi.png"))

    if args.stream_check:
        try:
            import river  # noqa: F401
        except ImportError:
            sys.exit("--stream-check needs river: pip install river")
        d = plot_cohort
        feats = [f for f in PRIMARY if f in d and d[f].notna().mean() >= 0.5]
        res, density = kswin_stream_check(d, feats, args.n_shuffles, args.kswin_alpha,
                                          args.kswin_window, args.kswin_stat)
        res.to_csv(os.path.join(args.out, "kswin_stream_check.csv"), index=False)
        plot_stream(res, os.path.join(args.out, "kswin_stream_check.png"))
        win = res["month"].isin([12, 1, 2, 3, 4])  # onset through offset
        o_tot, f_tot = res["alarms_ordered_mean"].sum(), res["alarms_shuffled_mean"].sum()
        lines += ["## Stream-order check (KSWIN)", "",
                  f"- Features monitored: {', '.join(feats)} (Bonferroni alpha = {args.kswin_alpha}/{len(feats)})",
                  f"- Stream density: {density:.1f} stays per composite day (about 12 real years stacked; "
                  f"a real ICU sees roughly 1/12 of this)",
                  f"- Season-ordered: {o_tot:.1f} alarms per run, {res.loc[win, 'alarms_ordered_mean'].sum() / max(o_tot, 1e-9):.0%} in Dec-Apr; "
                  f"mean sd across within-week shuffles {res['alarms_ordered_sd'].mean():.2f}",
                  f"- Fully shuffled: {f_tot:.1f} alarms per run, {res.loc[win, 'alarms_shuffled_mean'].sum() / max(f_tot, 1e-9):.0%} in Dec-Apr "
                  f"(5 of 12 months = 42% expected by chance)", ""]

    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()