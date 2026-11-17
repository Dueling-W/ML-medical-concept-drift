"""
validate.py -- checks between pipeline steps. Each check prints a short report and returns
True (pass) or False (fail); a failed check sends you back to the step that made the data.

    check_totals    after cohort.py: stays and P&I series match the feasibility run
    check_simulation after simulate.py: re-dated P&I stays keep season x weekday counts (v4)
    check_simulated_features  after simulate.py: all-cause and census follow the re-dated stays (v4)
    check_asof      after series.py: (to do)
    check_no_leak   after windows.py: (to do)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config
from composite_calendar import DROPPED, slot_reference

# Feasibility run (results/feas_out/summary.md), adult ICU stays.
FEASIBILITY = {
    "all": {"n_stays": 53_359, "pi_share": 0.1598, "summer_pi_mean": 22.10},
    "mv":  {"n_stays": 23_600, "pi_share": 0.1555, "summer_pi_mean": 9.30},
}
FEAS_SERIES = Path(__file__).resolve().parents[2] / "results" / "feas_out" / "series_{era}.csv"


def check_totals(stays, pi_final, era="all", summer_months=(6, 7, 8)):
    """
    Stays table and the final daily P&I series (364) -> True if they match the feasibility run:
        stay count exact, P&I share within 0.0005, Jun-Aug mean P&I/day within 0.005,
        and the daily P&I series equal to series_{era}.csv day by day (if that file exists).
    """
    exp = FEASIBILITY[era]
    month = slot_reference()["month"].to_numpy()
    pi_final = np.asarray(pi_final, dtype=float)

    rows = [
        ("adult ICU stays", len(stays), exp["n_stays"], len(stays) == exp["n_stays"]),
        ("P&I share of stays", round(stays["pi"].mean(), 4), exp["pi_share"],
         abs(stays["pi"].mean() - exp["pi_share"]) < 0.0005),
        ("summer mean P&I/day", round(pi_final[np.isin(month, summer_months)].mean(), 3),
         exp["summer_pi_mean"], abs(pi_final[np.isin(month, summer_months)].mean() - exp["summer_pi_mean"]) < 0.005),
    ]

    path = Path(str(FEAS_SERIES).format(era=era))
    if path.exists():
        ref = pd.read_csv(path)["pi_adm"].to_numpy(dtype=float)
        n_diff = int((ref != pi_final).sum()) if len(ref) == len(pi_final) else len(pi_final)
        rows.append(("days differing from feasibility series", n_diff, 0, n_diff == 0))
    else:
        rows.append((f"feasibility series ({path.name})", "not found", "-", True))

    return _report(f"check_totals (era={era})", rows)


def check_simulation(stays, sim, info, max_step=0.02, k_range=(0.8, 1.2)):
    """
    Original stays, re-dated stays (simulate.simulate_pi_stays), its info -> True if the simulation
    kept what MIMIC's date shift preserves and changed nothing else:
        same stays in the same order; non-P&I and DROPPED stays not moved; admit_slot_orig is the
        original slot; every P&I stay in the same season and weekday; P&I counts per season x weekday
        equal (so season totals and weekday counts are too); most P&I stays moved; the trend is
        smooth (day-to-day change < max_step, around the year) with k inside k_range.
    """
    from simulate import season_labels

    ref = slot_reference()
    season = season_labels(ref["month"].to_numpy())
    weekday = ref["weekday"].to_numpy()
    rows = [("stays, same IDs in the same order", len(sim), len(stays),
             len(sim) == len(stays) and (sim["ICUSTAY_ID"].to_numpy() == stays["ICUSTAY_ID"].to_numpy()).all())]

    pi = stays["pi"].to_numpy(bool)
    old, new = stays["admit_slot"].to_numpy(int), sim["admit_slot"].to_numpy(int)
    rows.append(("P&I flags unchanged", int((sim["pi"].to_numpy(bool) != pi).sum()), 0,
                 (sim["pi"].to_numpy(bool) == pi).all()))
    rows.append(("admit_slot_orig = original slot", int((sim["admit_slot_orig"].to_numpy(int) != old).sum()), 0,
                 (sim["admit_slot_orig"].to_numpy(int) == old).all()))
    moved_other = int((new[~pi] != old[~pi]).sum())
    rows.append(("non-P&I stays moved", moved_other, 0, moved_other == 0))
    dropped = old == DROPPED
    bad_drop = int((new[dropped] != DROPPED).sum() + (new[~dropped] == DROPPED).sum())
    rows.append(("DROPPED stays moved, or stays moved to DROPPED", bad_drop, 0, bad_drop == 0))

    ok = pi & ~dropped
    left = int(((season[new[ok]] != season[old[ok]]) | (weekday[new[ok]] != weekday[old[ok]])).sum())
    rows.append(("P&I stays that changed season or weekday", left, 0, left == 0))
    cell = lambda slots: np.bincount(season[slots] * 7 + weekday[slots], minlength=28)
    diff = int(np.abs(cell(new[ok]) - cell(old[ok])).sum())
    rows.append(("P&I count differences over the 28 season x weekday cells", diff, 0, diff == 0))
    share = float((new[ok] != old[ok]).mean())
    rows.append(("share of P&I stays moved", round(share, 3), "> 0.8", share > 0.8))

    from composite_calendar import slot_index
    land = slot_index(sim["INTIME"])
    off = int((land != new).sum())
    rows.append(("stays whose INTIME is not on their admit_slot", off, 0, off == 0))
    rows.append(("INTIME_orig = original INTIME", int((sim["INTIME_orig"] != stays["INTIME"]).sum()), 0,
                 (sim["INTIME_orig"] == stays["INTIME"]).all()))
    shift = sim["shift_days"].to_numpy(int)
    bad_shift = int(((shift % 7 != 0) | (np.abs(shift) > 7 * 27)).sum() + (shift[~pi] != 0).sum())
    rows.append(("shifts not whole weeks, over half a year, or on non-P&I stays", bad_shift, 0, bad_shift == 0))
    for col in ("OUTTIME", "DISCHTIME"):
        changed = int(((sim[col] - sim["INTIME"]) != (stays[col] - stays["INTIME"])).sum())
        rows.append((f"stays whose {col} - INTIME changed", changed, 0, changed == 0))

    trend, k = np.asarray(info["trend"], float), np.asarray(info["k"], float)
    step = float(np.max(np.abs(np.diff(np.r_[trend, trend[0]])) / trend))
    rows.append(("largest day-to-day trend change", f"{step:.2%}", f"< {max_step:.0%}", step < max_step))
    rows.append(("scale k range", f"{k.min():.3f}-{k.max():.3f}", f"in {k_range}",
                 k_range[0] < k.min() and k.max() < k_range[1]))
    return _report("check_simulation", rows)


def check_simulated_features(stays, sim, census_tol=0.005):
    """
    Original and re-dated stays -> True if the stay-based features moved with the P&I stays and
    nothing else changed: all-cause admissions keep their season x weekday counts and differ from
    the original exactly by (new P&I - original P&I) per day; census patient-days within census_tol
    of the original (only noons that fall in ISO week 53 can differ); non-P&I census unchanged.
    Uses series.daily_count and series.census_at_noon, the functions the features are built with.
    """
    import series
    from simulate import season_labels

    ref = slot_reference()
    cell = season_labels(ref["month"].to_numpy()) * 7 + ref["weekday"].to_numpy()
    by_cell = lambda v: np.bincount(cell, weights=v, minlength=28)
    ac_old, ac_new = series.daily_count(stays), series.daily_count(sim)
    pi_old, pi_new = series.daily_count(stays, "pi"), series.daily_count(sim, "pi")
    rows = []
    d = float(np.abs(by_cell(ac_new) - by_cell(ac_old)).sum())
    rows.append(("all-cause: count differences over season x weekday cells", d, 0, d == 0))
    d = float(np.abs((ac_new - ac_old) - (pi_new - pi_old)).sum())
    rows.append(("all-cause change minus P&I change, summed over days", d, 0, d == 0))
    moved = float(np.abs(ac_new - ac_old).sum())
    rows.append(("all-cause: admissions moved between days", moved, "> 0", moved > 0))

    c_old, c_new = series.census_at_noon(stays), series.census_at_noon(sim)
    rel = abs(c_new.sum() - c_old.sum()) / c_old.sum()
    rows.append(("census: patient-days vs original", f"{c_new.sum():.0f} vs {c_old.sum():.0f} ({rel:.3%})",
                 f"within {census_tol:.1%}", rel < census_tol))
    other = ~stays["pi"].to_numpy(bool)
    d = float(np.abs(series.census_at_noon(sim[other]) - series.census_at_noon(stays[other])).sum())
    rows.append(("census of non-P&I stays: differences", d, 0, d == 0))
    d = float(np.abs(series.census_at_noon(sim[~other]) - series.census_at_noon(stays[~other])).sum())
    rows.append(("census of P&I stays: patient-days moved", d, "> 0", d > 0))
    return _report("check_simulated_features", rows)


def plot_simulation(pi_orig, pi_sim, info, path):
    """
    Original vs simulated daily P&I (364 each), simulate info -> PNG at `path`, two panels:
        1  weekly mean per day: original, simulated, and the ILINet trend (expected count per day)
        2  mean count by weekday and season, original vs simulated (equal by construction)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simulate import season_labels

    ref = slot_reference()
    starts = [i for i in range(1, len(ref)) if ref["month"][i] != ref["month"][i - 1]]
    bounds = [i for i in starts if ref["month"][i] in (9, 12, 3)]
    wk = np.arange(len(pi_orig)) // 7
    weekly = lambda v: pd.Series(np.asarray(v, float)).groupby(wk).mean().to_numpy()
    xw = np.arange(52) * 7 + 3

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [3, 2]})
    ax = axes[0]
    ax.step(xw, weekly(pi_orig), where="mid", color="grey", lw=1.3, label="original (MIMIC dates)")
    ax.step(xw, weekly(pi_sim), where="mid", color="C0", lw=1.6, label="simulated (re-dated along ILINet)")
    ax.plot(np.arange(len(pi_orig)), info["trend"], color="C1", lw=2,
            label=f"trend k(d) x ({info['a']:.1f} + {info['b']:.1f} x %ILI)")
    for b in bounds:
        ax.axvline(b, color="red", ls="--", lw=0.8)
    ax.set_xticks(starts)
    ax.set_xticklabels([ref["date"][i].strftime("%b") for i in starts], fontsize=8)
    ax.set_xlim(0, len(ref) - 1)
    ax.set_ylabel("P&I admissions / day (weekly mean)")
    ax.set_title("P&I series: original vs simulated; season totals and season x weekday counts are equal", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    season, weekday = season_labels(ref["month"].to_numpy()), ref["weekday"].to_numpy()
    names, days = ["Jun-Aug", "Sep-Nov", "Dec-Feb", "Mar-May"], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for s in range(4):
        x = np.arange(7) + s * 8
        o = [np.asarray(pi_orig, float)[(season == s) & (weekday == d)].mean() for d in range(7)]
        n = [np.asarray(pi_sim, float)[(season == s) & (weekday == d)].mean() for d in range(7)]
        ax.bar(x - 0.2, o, 0.4, color="grey", label="original" if s == 0 else None)
        ax.bar(x + 0.2, n, 0.4, color="C0", label="simulated" if s == 0 else None)
        ax.text(x.mean(), 32, names[s], ha="center", fontsize=9)
    ax.set_xticks(np.concatenate([np.arange(7) + s * 8 for s in range(4)]))
    ax.set_xticklabels(days * 4, fontsize=7)
    ax.set_ylabel("mean P&I / day")
    ax.set_ylim(0, 34)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def check_asof(asof, final, triangle):
    """
    As-of matrix (364, L), final daily counts (364), reporting triangle -> True if consistent:
        * NaN exactly where t-k < 0 (no wrap), whole non-negative numbers elsewhere
        * never above final:   asof[t, k] <= final[t-k]
        * only ever grows:     asof[t+1, k+1] >= asof[t, k]   (same day s, viewed one day later)
    Against the reporting triangle:
        * row totals of the triangle equal final
        * exact:               asof[t, k] == sum of triangle[t-k, 0..k]
        * equal once the delay has passed: asof[t, k] == final[t-k] for every day whose
          patients were all discharged within k days (L is much shorter than the longest delay,
          so this is checked day by day rather than "for k >= D")
    Also prints the share of the final count known at each k (information, not pass/fail).

    The triangle is required: final counts passed in as inputs (the main leak) pass every rule
    in the first group, and only the exact comparison against the triangle catches them.
    """
    asof = np.asarray(asof, dtype=float)
    final = np.asarray(final, dtype=float)
    n, L = asof.shape
    t = np.arange(n)[:, None]
    k = np.arange(L)[None, :]
    s = t - k                                   # the day each entry looks back at
    before_start = s < 0
    past_final = final[np.clip(s, 0, None)]     # final count of day s (clip only to keep indexing valid)
    vals = asof[~before_start]

    rows = [
        ("shape", asof.shape, (len(final), L), asof.shape[0] == len(final)),
        ("NaN exactly where t-k < 0", int(np.isnan(asof).sum()), int(before_start.sum()),
         np.array_equal(np.isnan(asof), before_start)),
        ("non-negative whole numbers", bool((vals >= 0).all() and (vals == np.round(vals)).all()), True,
         bool((vals >= 0).all() and (vals == np.round(vals)).all())),
    ]

    above = (asof > past_final) & ~before_start
    rows.append(("entries above final", int(above.sum()), 0, not above.any()))

    later, earlier = asof[1:, 1:], asof[:-1, :-1]
    both = ~np.isnan(later) & ~np.isnan(earlier)
    shrinks = (later < earlier) & both
    rows.append(("entries that shrink when viewed a day later", int(shrinks.sum()), 0, not shrinks.any()))

    triangle = np.asarray(triangle)
    known = np.cumsum(triangle, axis=1)
    D = triangle.shape[1] - 1
    rows.append(("triangle row totals == final", bool(np.array_equal(triangle.sum(axis=1), final)), True,
                 bool(np.array_equal(triangle.sum(axis=1), final))))
    expect = np.where(before_start, np.nan, known[np.clip(s, 0, None), np.minimum(k, D)])
    wrong = ~before_start & (asof != expect)
    rows.append(("entries differing from triangle", int(wrong.sum()), 0, not wrong.any()))
    # days complete by k: no patients with delay > k
    last_delay = np.where(triangle.any(axis=1), D - np.argmax(triangle[:, ::-1] > 0, axis=1), -1)
    complete = ~before_start & (last_delay[np.clip(s, 0, None)] <= k)
    not_equal = complete & (asof != past_final)
    rows.append((f"complete days not equal to final (of {int(complete.sum())})", int(not_equal.sum()), 0,
                 not not_equal.any()))

    passed = _report("check_asof", rows)
    share = np.nansum(asof, axis=0) / np.where(before_start, 0, past_final).sum(axis=0)
    print("  share of final known, k = 0.." + str(L - 1) + ": " + " ".join(f"{x:.2f}" for x in share))
    return passed


def check_feature_lags(table, raw_columns, pretrain_mask, stays):
    """
    Feature table after assemble and fill_leading, the raw {name: (values, lag)} it came from, the
    pre-train mask, the stays table -> True if every one-column feature is its raw values shifted by
    its lag, the rows before the first known value hold the summer mean, nothing is NaN, and each
    patient-level feature equals a daily mean rebuilt here with pandas (not with daily_stay_mean).
    """
    rows = []
    n = len(table)
    for name, (values, lag) in raw_columns.items():
        if isinstance(values, pd.DataFrame):            # weekday one-hot: no lag, checked elsewhere
            continue
        raw = np.asarray(values, dtype=float)
        got = table[name].to_numpy(dtype=float)
        g = 0 if lag is None else int(lag)
        shifted = np.r_[np.full(g, np.nan), raw[:n - g]]
        known = ~np.isnan(shifted)
        wrong = int((~np.isclose(got[known], shifted[known])).sum())
        rows.append((f"{name}: rows differing from the raw value {g} day(s) earlier", wrong, 0, wrong == 0))
        if (~known).any():
            fill = np.nanmean(shifted[pretrain_mask])
            bad_fill = int((~np.isclose(got[~known], fill)).sum())
            rows.append((f"{name}: rows before the first known value not the summer mean ({fill:.2f})",
                         bad_fill, 0, bad_fill == 0))
        nan = int(np.isnan(got).sum())
        rows.append((f"{name}: NaN rows", nan, 0, nan == 0))

    stay_csv = pd.read_csv(config.STAY_FEATURES["csv"])
    for name, col in config.STAY_FEATURES["columns"].items():
        if name not in raw_columns:
            continue
        joined = stays[["ICUSTAY_ID", "admit_slot"]].merge(
            stay_csv[["icustay_id", col]], left_on="ICUSTAY_ID", right_on="icustay_id", how="inner")
        joined = joined[(joined["admit_slot"] >= 0) & joined[col].notna()]
        by_slot = joined.groupby("admit_slot")[col].agg(["mean", "size"]).reindex(range(n))
        raw = np.asarray(raw_columns[name][0], dtype=float)
        wrong = int((~np.isclose(raw, by_slot["mean"].to_numpy(), equal_nan=True)).sum())
        rows.append((f"{name}: daily means differing from a pandas groupby ({len(joined)} stays)", wrong, 0, wrong == 0))
        few = int(by_slot["size"].fillna(0).lt(10).sum())
        rows.append((f"{name}: slots with fewer than 10 stays", few, 0, few == 0))
    return _report("check_feature_lags", rows)


def check_no_leak(pre, stream, triangle, features, scaler, pretrain_mask, lookback, horizon, label_delay):
    """
    Pre-train and stream samples (scaled, from windows.split_samples), the reporting triangle,
    the UNSCALED feature table, the scaler, pre-train mask -> True if no sample uses anything it
    could not have known.

    Expected values are rebuilt from the triangle and the feature table, not from asof_matrix or
    make_samples, so a bug in either shows up as a mismatch:
        * day arithmetic: window starts at slot >= 0, target = origin + H, available = target + D
        * as-of inputs:  step j (day u = t-L+1+j) == triangle count for day u known by day t
        * feature inputs: step j == feature-table row u, and u <= t
        * labels:        y == count for the target day known on its available day (t+H+D)
        * scaler:        refitting on pre-train days alone gives the same numbers
        * split:         pre-train windows and labels lie inside pre-train; stream labels in stream
    """
    known = np.cumsum(np.asarray(triangle), axis=1)
    D_max = known.shape[1] - 1
    m_c, s_c = scaler["count"]
    feat_cols = list(features.columns)
    rows = []

    for name, smp in (("pre-train", pre), ("stream", stream)):
        X, y, t = smp["X"], smp["y"], smp["origin"]
        n = len(y)
        rows.append((f"{name}: channels", smp["channels"], ["pi_asof"] + feat_cols,
                     smp["channels"] == ["pi_asof"] + feat_cols))

        bad_days = int(((t - lookback + 1) < 0).sum() + (smp["target_day"] != t + horizon).sum()
                       + (smp["label_available"] != t + horizon + label_delay).sum())
        rows.append((f"{name}: day arithmetic errors", bad_days, 0, bad_days == 0))

        rows += _input_rows(name, smp, known, features, scaler, lookback)

        target = smp["target_day"]
        known_at_avail = known[target, min(label_delay, D_max)]
        got_y = y * s_c + m_c
        y_ahead = int((got_y > known_at_avail + 1e-6).sum())
        y_wrong = int((~np.isclose(got_y, known_at_avail)).sum())
        rows.append((f"{name}: labels above count known on available day", y_ahead, 0, y_ahead == 0))
        rows.append((f"{name}: labels differing from triangle (n={n})", y_wrong, 0, y_wrong == 0))

    # scaler: refit from pre-train days only
    F = features
    label_raw = known[:, min(label_delay, D_max)].astype(float)
    off = 0
    # the one documented exception: temperature normals are climatology (known in advance, not
    # stream observations), scaled over the full year when config.TEMPERATURE["scale_on"] says so
    full_year = {"temp_normal"} if config.TEMPERATURE["scale_on"] == "full_year" else set()
    for c, (m, s) in scaler["features"].items():
        v = F[c].to_numpy(dtype=float)
        v = v if c in full_year else v[pretrain_mask]
        sd = np.nanstd(v) or 1.0
        off += int(not (np.isclose(m, np.nanmean(v)) and np.isclose(s, sd)))
    if full_year & set(scaler["features"]):
        rows.append(("scaled over the full year (climatology, by config)", sorted(full_year), sorted(full_year), True))
    lab = label_raw[pretrain_mask]
    off += int(not (np.isclose(m_c, lab.mean()) and np.isclose(s_c, lab.std() or 1.0)))
    rows.append(("scaler values not matching a pre-train-only fit", off, 0, off == 0))

    # split
    pre_out = int((~pretrain_mask[pre["target_day"]]).sum()
                  + (~pretrain_mask[pre["origin"] - lookback + 1]).sum())
    stream_out = int(pretrain_mask[stream["target_day"]].sum())
    overlap = len(set(pre["origin"]) & set(stream["origin"]))
    rows.append(("pre-train samples reaching outside pre-train", pre_out, 0, pre_out == 0))
    rows.append(("stream samples with a pre-train label", stream_out, 0, stream_out == 0))
    rows.append(("origins in both sets", overlap, 0, overlap == 0))

    return _report("check_no_leak", rows)


def _input_rows(name, smp, known, features, scaler, lookback):
    """Check rows for the inputs X of one sample set: as-of channel vs the triangle, features vs the table."""
    X, t = smp["X"], smp["origin"]
    D_max = known.shape[1] - 1
    m_c, s_c = scaler["count"]
    feat_cols = list(features.columns)
    rows = []
    # window days, oldest first: u[i, j] = t_i - L + 1 + j ; k = t - u
    u = t[:, None] - lookback + 1 + np.arange(lookback)[None, :]
    k = t[:, None] - u
    expect_asof = known[u, np.minimum(k, D_max)]
    got_asof = X[:, :, 0] * s_c + m_c
    ahead = int((got_asof > expect_asof + 1e-6).sum())
    wrong = int((~np.isclose(got_asof, expect_asof)).sum())
    rows.append((f"{name}: as-of inputs above what was known at origin", ahead, 0, ahead == 0))
    rows.append((f"{name}: as-of inputs differing from triangle", wrong, 0, wrong == 0))

    F = features.to_numpy(dtype=float)
    got_f = X[:, :, 1:].copy()
    for j, c in enumerate(feat_cols):
        if c in scaler["features"]:
            m, s = scaler["features"][c]
            got_f[:, :, j] = got_f[:, :, j] * s + m
    wrong_f = int((~np.isclose(got_f, F[u])).sum()) if feat_cols else 0
    late = int((u > t[:, None]).sum())
    rows.append((f"{name}: feature inputs differing from table row (or from after origin)", wrong_f + late, 0,
                 wrong_f + late == 0))
    return rows


def check_target(sets, triangle, features, scaler, target_scale, pretrain_mask, first, last, lookback, label_delay):
    """
    One sum target's sample sets {"pretrain", "gap", "stream"} (inputs scaled; y scaled with
    target_scale; y_raw in counts) -> True if no sample uses anything it could not have known and
    the split keeps every pre-train label day out of the scored stream.

    Expected values are rebuilt from the triangle, not from windows.window_labels:
        * day arithmetic: first_day = t+first, target_day = t+last, available = target_day + D
        * inputs:         as in check_no_leak (as-of vs triangle, features vs table)
        * labels:         y_raw = sum over the window of each day's count known D days after it
                          (all of them known by the window's available day); y = scaled y_raw
        * scale:          target_scale = window days x the daily count scale (pre-train days only)
        * split:          pre-train windows inside pre-train; stream windows inside the stream;
                          gap windows straddle; no stream label day is a pre-train label day;
                          origins in one set only and consecutive across the three
    """
    known = np.cumsum(np.asarray(triangle), axis=1)
    D_max = known.shape[1] - 1
    day_label = known[:, min(label_delay, D_max)].astype(float)
    m_y, s_y = target_scale
    rows = []
    for name, smp in sets.items():
        if len(smp["origin"]) == 0:
            continue
        t = smp["origin"]
        bad = int(((t - lookback + 1) < 0).sum() + (smp["first_day"] != t + first).sum()
                  + (smp["target_day"] != t + last).sum() + (smp["label_available"] != t + last + label_delay).sum())
        rows.append((f"{name}: day arithmetic errors", bad, 0, bad == 0))
        rows += _input_rows(name, smp, known, features, scaler, lookback)
        want = np.array([day_label[a:b + 1].sum() for a, b in zip(smp["first_day"], smp["target_day"])])
        wrong = int((~np.isclose(smp["y_raw"], want)).sum())
        rows.append((f"{name}: labels differing from the window sum of the triangle (n={len(t)})", wrong, 0, wrong == 0))
        unscaled = int((~np.isclose(smp["y"] * s_y + m_y, smp["y_raw"])).sum())
        rows.append((f"{name}: y not the scaled y_raw", unscaled, 0, unscaled == 0))

    pre, gap, st = sets["pretrain"], sets["gap"], sets["stream"]
    days = last - first + 1
    lab = day_label[pretrain_mask]
    ok_scale = np.isclose(m_y, days * lab.mean()) and np.isclose(s_y, days * (lab.std() or 1.0))
    rows.append(("target scale = window days x a pre-train-only daily fit", bool(ok_scale), True, bool(ok_scale)))

    pre_out = int((~pretrain_mask[pre["target_day"]]).sum())
    st_out = int(pretrain_mask[st["first_day"]].sum())
    gap_bad = int((~pretrain_mask[gap["first_day"]] | pretrain_mask[gap["target_day"]]).sum())
    rows.append(("pre-train windows reaching into the stream", pre_out, 0, pre_out == 0))
    rows.append(("stream windows reaching into pre-train", st_out, 0, st_out == 0))
    rows.append(("gap windows that do not straddle", gap_bad, 0, gap_bad == 0))

    def days(s):
        return {d for a, b in zip(s["first_day"], s["target_day"]) for d in range(int(a), int(b) + 1)}
    shared = len(days(pre) & days(st))
    rows.append(("label days shared by pre-train and stream", shared, 0, shared == 0))
    origins = np.concatenate([pre["origin"], gap["origin"], st["origin"]])
    consecutive = bool((np.diff(origins) == 1).all())
    rows.append(("origins consecutive across pre-train, gap, stream", consecutive, True, consecutive))
    return _report(f"check_target ({first}..{last})", rows)


def plot_series(features, pi_final, label, asof, path, ks=(0, 7, 13)):
    """
    One panel per series across the composite year -> PNG at `path`:
    final P&I, label, as-of P&I at a few look-backs, then each non-weekday feature column.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = slot_reference()
    starts = [i for i in range(1, len(ref)) if ref["month"][i] != ref["month"][i - 1]]
    panels = [("P&I ICU admissions/day: final vs label (known 30 days later)",
               [("final", pi_final), ("label", label)])]
    panels.append(("P&I as known on day t, for day t-k", [(f"k={k}", asof[:, k]) for k in ks]))
    for c in features.columns:
        if not str(c).startswith("weekday_"):
            panels.append((c, [(c, features[c].to_numpy(dtype=float))]))

    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.6 * len(panels)), sharex=True, squeeze=False)
    for ax, (title, lines) in zip(axes[:, 0], panels):
        for lab, y in lines:
            ax.plot(pd.Series(y).rolling(7, center=True, min_periods=1).mean(), lw=1.4, label=f"{lab} (7-day mean)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    ax = axes[-1, 0]
    ax.set_xticks(starts)
    ax.set_xticklabels([ref["date"][i].strftime("%b") for i in starts], fontsize=8)
    ax.set_xlim(0, len(ref) - 1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ilinet(df, variants, pi_final, seasons, path):
    """
    ILINet trend line -> PNG at `path`, three panels over the composite year (ISO week 22 first):
        1  climatology variants {label: ilinet_climatology output}
        2  each composite year (week 22 .. week 21) of the seasons used, H1N1 2009 highlighted
        3  MIMIC P&I per day, weekly mean (pi_final, 364), against the least-squares line a + b * %ILI
           of each variant: how well the ILINet shape alone explains the composite P&I weeks
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io_external import composite_order

    ref = slot_reference()
    week_ref = ref.iloc[::7].reset_index(drop=True)                  # first slot (Monday) of each composite week
    starts = [i for i in range(1, 52) if week_ref["month"][i] != week_ref["month"][i - 1]]
    bounds = [i for i in starts if week_ref["month"][i] in (9, 12, 3)]  # meteorological seasons
    x = np.arange(52)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax = axes[0]
    for label, clim in variants.items():
        ax.plot(x, composite_order(clim)["pct_ili"].to_numpy(), lw=1.8, marker=".", label=label)
    ax.set_ylabel("%ILI (weighted)")
    ax.set_title(f"ILINet {config.ILINET['region']}: %ILI by ISO week, seasons {seasons[0]}-{str(seasons[1] + 1)[2:]}",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    wed = df["week_start"] + pd.Timedelta(days=3)
    iso = wed.dt.isocalendar()
    d = df.assign(cx=(iso["week"].astype(int) - config.FIRST_ISO_WEEK) % 52,
                  cyear=np.where(iso["week"] >= config.FIRST_ISO_WEEK, iso["year"], iso["year"] - 1))
    d = d[(d["season"] >= seasons[0]) & (d["season"] <= seasons[1]) & (iso["week"] <= 52)]
    for yr, g in d.groupby("cyear"):
        hot = yr in (2008, 2009)
        ax.plot(g["cx"], g[config.ILINET["value"]], lw=1.6 if hot else 0.8, alpha=1 if hot else 0.45,
                color=None if hot else "grey", label=f"{yr}-{str(yr + 1)[2:]}" if hot else None)
    ax.set_ylabel("%ILI (weighted)")
    ax.set_title("Each composite year (late May to late May); H1N1 2009 spring and fall waves highlighted", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    weekly = pd.Series(pi_final).groupby(np.arange(len(pi_final)) // 7).mean().to_numpy()
    ax.plot(x, weekly, color="black", lw=1.4, marker=".", label="MIMIC P&I per day (weekly mean)")
    for label, clim in variants.items():
        ili = composite_order(clim)["pct_ili"].to_numpy()
        b, a = np.polyfit(ili, weekly, 1)
        r2 = 1 - np.sum((weekly - (a + b * ili)) ** 2) / np.sum((weekly - weekly.mean()) ** 2)
        ax.plot(x, a + b * ili, lw=1.4, label=f"{a:.1f} + {b:.1f} x %ILI ({label}), R2 {r2:.2f}")
    ax.set_ylabel("P&I admissions / day")
    ax.set_title("MIMIC composite P&I vs the ILINet shape, linear fit by week (shape check only)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")

    for ax in axes:
        for b_ in bounds:
            ax.axvline(b_ - 0.5, color="red", ls="--", lw=0.8)
    axes[-1].set_xticks(starts)
    axes[-1].set_xticklabels([week_ref["date"][i].strftime("%b") for i in starts], fontsize=8)
    axes[-1].set_xlim(-0.5, 51.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _report(title, rows):
    """Print one line per check; return True if all passed."""
    print(title)
    for name, got, want, ok in rows:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {got} (expected {want})")
    passed = all(ok for *_, ok in rows)
    print(f"  -> {'PASS' if passed else 'FAIL'}")
    return passed
