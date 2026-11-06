"""
validate.py -- checks between pipeline steps. Each check prints a short report and returns
True (pass) or False (fail); a failed check sends you back to the step that made the data.

    check_totals    after cohort.py: stays and P&I series match the feasibility run
    check_asof      after series.py: (to do)
    check_no_leak   after windows.py: (to do)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config
from composite_calendar import slot_reference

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


def _report(title, rows):
    """Print one line per check; return True if all passed."""
    print(title)
    for name, got, want, ok in rows:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {got} (expected {want})")
    passed = all(ok for *_, ok in rows)
    print(f"  -> {'PASS' if passed else 'FAIL'}")
    return passed
