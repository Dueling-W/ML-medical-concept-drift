"""
plots.py -- figures for the stream results (static PNGs for the report).

    forecast_vs_actual(logs_by_condition, ds, path)   one panel per condition over the composite
                                                      year: actual, forecast, alarms and updates
    monthly_mae(runs, ds, path, model="lstm")         MAE by month of target day, one line per condition
    cost_vs_accuracy(summary, path, model="lstm")     MAE against number of updates (mean +- SD over seeds)

Each condition keeps one colour in every figure (fixed order, never cycled). Two of the colours
are low-contrast on white, so every series is also named in text (panel titles, point labels,
or the legend).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import metrics  # noqa: E402

# condition -> colour, in the fixed categorical order (reference palette slots 1-5)
COLORS = {
    "static": "#2a78d6",
    "monthly": "#eb6834",
    "constant": "#1baf7a",
    "triggered": "#eda100",
    "matched_budget": "#e87ba4",
}
INK, INK_2, INK_3, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
              7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_3)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _month_ticks(ax, ds, lo, hi):
    days = np.arange(lo, hi + 1)
    m = ds["slot_month"]
    starts = [d for d in days if d > 0 and m[d] != m[d - 1]]
    ax.set_xticks(starts, [MONTH_ABBR[int(m[d])] for d in starts])
    ax.set_xlim(lo, hi)


def forecast_vs_actual(logs_by_condition, ds, path, title=None, smooth=7):
    """
    logs_by_condition = {condition: logs from run_stream} (one seed) -> PNG at path.
    x = target day. Actual daily counts as grey dots and their trailing 7-day mean in ink;
    forecast as the condition's line. Alarms: dashed vertical lines on the day they fired.
    Trained updates: ticks along the bottom on the day they ran.
    """
    conds = [c for c in COLORS if c in logs_by_condition]
    fig, axes = plt.subplots(len(conds), 1, figsize=(10, 2.1 * len(conds) + 0.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    first = logs_by_condition[conds[0]]["daily"].sort_values("target_day")
    td = first["target_day"].to_numpy()
    actual = first["actual"].to_numpy(float)
    actual_smooth = pd.Series(actual).rolling(smooth, min_periods=1).mean()
    # alarms and updates sit on day t, which starts a week before the first target day
    lo, hi = int(min(td.min(), first["t"].min())), int(td.max())

    for ax, c in zip(axes, conds):
        logs = logs_by_condition[c]
        d = logs["daily"].sort_values("target_day")
        _style(ax)
        ax.scatter(td, actual, s=6, color=INK_3, alpha=0.5, linewidths=0, label="actual (daily)")
        ax.plot(td, actual_smooth, color=INK, linewidth=1.4, label=f"actual ({smooth}-day mean)")
        ax.plot(d["target_day"], d["forecast"], color=COLORS[c], linewidth=2, label="forecast")
        for t in logs.get("alarms", pd.DataFrame(columns=["t"]))["t"]:
            ax.axvline(t, color=INK_2, linestyle=(0, (4, 3)), linewidth=1)
        upd = logs.get("updates")
        if upd is not None and len(upd):
            tr = upd.loc[upd["trained"].astype(bool), "t"].to_numpy()
            ax.plot(tr, np.full(len(tr), 0.02), transform=ax.get_xaxis_transform(), linestyle="none",
                    marker="|", markersize=8, color=COLORS[c], clip_on=False)
            n = len(tr)
        else:
            n = 0
        mae = float(np.abs(d["forecast"] - d["actual"]).mean())
        ax.text(0.005, 0.95, f"{c}  ·  MAE {mae:.2f}  ·  {n} updates", transform=ax.transAxes,
                ha="left", va="top", fontsize=10, color=INK, fontweight="bold")
        ax.set_ylabel("P&I / day", fontsize=9, color=INK_2)

    _month_ticks(axes[-1], ds, lo, hi)
    axes[-1].set_xlabel("composite year: forecast and actual at the target day; alarms and fine-tunes "
                        "on the day they happened", fontsize=9, color=INK_2)
    handles = [
        plt.Line2D([], [], color=INK_3, marker="o", linestyle="none", markersize=4, label="actual (daily)"),
        plt.Line2D([], [], color=INK, linewidth=1.4, label=f"actual ({smooth}-day mean)"),
        plt.Line2D([], [], color=INK_2, linewidth=2, label="forecast (condition colour)"),
        plt.Line2D([], [], color=INK_2, linestyle=(0, (4, 3)), linewidth=1, label="KSWIN alarm"),
        plt.Line2D([], [], color=INK_2, marker="|", linestyle="none", markersize=8, label="fine-tune"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK_2)
    if title:
        fig.suptitle(title, y=1.04, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def monthly_mae_frame(runs, ds, model="lstm"):
    """runs (as for metrics.summarize) -> DataFrame: rows = condition, columns = month, MAE averaged over seeds."""
    rows = {}
    for r in runs:
        if r["model"] != model:
            continue
        tab = metrics.monthly_table(r["logs"]["daily"], ds).set_index("month")["mae"].drop("all")
        rows.setdefault(r["condition"], []).append(tab)
    return pd.DataFrame({c: pd.concat(v, axis=1).mean(axis=1) for c, v in rows.items()}).T


def monthly_mae(runs, ds, path, model="lstm", title=None):
    """MAE by month of the target day, one line per condition (mean over seeds) -> PNG at path."""
    frame = monthly_mae_frame(runs, ds, model)
    months = list(frame.columns)
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(ax)
    for c in [c for c in COLORS if c in frame.index]:
        y = frame.loc[c].to_numpy(float)
        ax.plot(x, y, color=COLORS[c], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=c)
    ax.set_xticks(x, [MONTH_ABBR[int(m)] for m in months])
    ax.set_xlim(-0.3, len(months) - 0.7)
    ax.set_ylabel("MAE (P&I admissions / day)", fontsize=9, color=INK_2)
    ax.set_xlabel("month of target day", fontsize=9, color=INK_2)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK_2)
    ax.set_title(title or f"{model}: forecast error by month", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def cost_vs_accuracy(summary, path, model="lstm", title=None):
    """
    summary from metrics.summarize -> PNG at path. x = trained updates (symlog, since static is 0),
    y = MAE; error bars = SD over seeds (none with one seed). Each point is labelled.
    """
    s = summary[summary["model"] == model]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    points = []
    for c in [c for c in COLORS if c in set(s["condition"])]:
        r = s[s["condition"] == c].iloc[0]
        xerr = None if np.isnan(r["n_updates_sd"]) else r["n_updates_sd"]
        yerr = None if np.isnan(r["mae_sd"]) else r["mae_sd"]
        ax.errorbar(r["n_updates_mean"], r["mae_mean"], xerr=xerr, yerr=yerr, fmt="o", markersize=9,
                    color=COLORS[c], markeredgecolor="white", markeredgewidth=2, ecolor=COLORS[c],
                    elinewidth=1.5, capsize=0, zorder=3)
        points.append((c, r["n_updates_mean"], r["mae_mean"]))
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.3, max(10, s["n_updates_mean"].max()) * 2.5)

    # labels to the right of each point; points at nearly the same spot (triggered and matched
    # budget share an update count) get their labels stepped apart vertically, in screen space
    fig.canvas.draw()
    placed = []
    for c, x, y in sorted(points, key=lambda p: -p[2]):
        px, py = ax.transData.transform((x, y))
        dy = 6
        for qx, qy in placed:
            if abs(px - qx) < 90 and abs((py + dy) - qy) < 30:
                dy = qy - py - 30
        placed.append((px, py + dy))
        ax.annotate(f"{c}\n{y:.2f}", (x, y), xytext=(8, dy), textcoords="offset points",
                    fontsize=9, color=INK_2, va="bottom" if dy >= 0 else "top")
    ax.set_xlabel("fine-tuning updates over the stream (symlog)", fontsize=9, color=INK_2)
    ax.set_ylabel("MAE, whole stream (P&I / day)", fontsize=9, color=INK_2)
    ax.set_title(title or f"{model}: accuracy against retraining cost", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- run figures (all seeds)
# One figure each for a whole run; results_io.write_run draws these three.
def _days_per_window(ds):
    return ds["target"]["last"] - ds["target"]["first"] + 1


def forecast_grid(daily, ds, path, smooth=7):
    """
    All daily logs of a run (columns model, seed, condition + run_stream's daily columns) -> PNG.
    One panel per condition (rows) and model (columns): the actual count (trailing mean) in ink,
    the forecast's mean over seeds in the condition's colour, and its seed range as a band.
    Counts are per day (a weekly sum / 7), so every target reads on the same scale.
    """
    per_day = _days_per_window(ds)
    models = list(dict.fromkeys(daily["model"]))
    conds = [c for c in COLORS if c in set(daily["condition"])]
    fig, axes = plt.subplots(len(conds), len(models), figsize=(4.6 * len(models) + 0.6, 1.9 * len(conds) + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    first = daily[(daily.model == models[0]) & (daily.condition == conds[0])]
    actual = first.groupby("target_day")["actual"].first().sort_index() / per_day
    actual_s = actual.rolling(smooth, min_periods=1).mean()
    lo, hi = int(actual.index.min()), int(actual.index.max())
    for j, m in enumerate(models):
        for i, c in enumerate(conds):
            ax = axes[i, j]
            _style(ax)
            d = daily[(daily.model == m) & (daily.condition == c)]
            f = d.pivot_table(index="target_day", columns="seed", values="forecast") / per_day
            ax.plot(actual_s.index, actual_s.to_numpy(), color=INK, linewidth=1.2)
            ax.fill_between(f.index, f.min(axis=1), f.max(axis=1), color=COLORS[c], alpha=0.25, linewidth=0)
            ax.plot(f.index, f.mean(axis=1), color=COLORS[c], linewidth=1.8)
            mae = d["abs_error"].mean() / per_day
            ax.text(0.01, 0.95, f"{m} · {c} · MAE/day {mae:.2f}", transform=ax.transAxes, ha="left",
                    va="top", fontsize=8, color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel("P&I / day", fontsize=8, color=INK_2)
    for j in range(len(models)):
        _month_ticks(axes[-1, j], ds, lo, hi)
    handles = [plt.Line2D([], [], color=INK, linewidth=1.2, label=f"actual ({smooth}-day mean)"),
               plt.Line2D([], [], color=INK_2, linewidth=1.8, label="forecast, mean over seeds (condition colour)"),
               matplotlib.patches.Patch(color=INK_3, alpha=0.3, label="range over seeds")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def monthly_mae_grid(monthly, path):
    """
    results_io's monthly table (model, condition, month, mae_per_day_mean, mae_per_day_sd) -> PNG.
    One panel per model, one line per condition: MAE per day by month of the target day, mean over
    seeds, with the seed SD as a band.
    """
    mo = monthly[monthly["month"] != "all"]
    months = list(dict.fromkeys(mo["month"]))
    models = list(dict.fromkeys(mo["model"]))
    x = np.arange(len(months))
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        _style(ax)
        for c in [c for c in COLORS if c in set(mo["condition"])]:
            d = mo[(mo.model == m) & (mo.condition == c)].set_index("month").loc[months]
            y, sd = d["mae_per_day_mean"].to_numpy(float), d["mae_per_day_sd"].fillna(0).to_numpy(float)
            ax.fill_between(x, y - sd, y + sd, color=COLORS[c], alpha=0.15, linewidth=0)
            ax.plot(x, y, color=COLORS[c], linewidth=1.8, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=1, label=c)
        ax.set_xticks(x, [MONTH_ABBR[int(k)] for k in months])
        ax.set_title(m, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("month of target day", fontsize=8, color=INK_2)
    axes[0, 0].set_ylabel("MAE per day (mean ± SD over seeds)", fontsize=8, color=INK_2)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def update_timeline(events, daily, ds, path, smooth=7):
    """
    events (model, seed, condition, t, kind = "alarm" | "update", trained) and the daily logs -> PNG.
    Top: the actual count per day (trailing mean). Below: one row per model x seed, with KSWIN
    alarms (triangles), triggered updates and matched-budget updates on the day they happened.
    """
    per_day = _days_per_window(ds)
    first = daily[(daily.model == daily.model.iloc[0]) & (daily.condition == daily.condition.iloc[0])]
    actual = first.groupby("target_day")["actual"].first().sort_index() / per_day
    lo = int(min(actual.index.min(), daily["t"].min()))
    hi = int(actual.index.max())
    rows = list(dict.fromkeys(zip(events["model"], events["seed"]))) or \
        list(dict.fromkeys(zip(daily["model"], daily["seed"])))
    fig, (top, ax) = plt.subplots(2, 1, figsize=(10, 1.6 + 0.28 * len(rows) + 1.0), sharex=True,
                                  gridspec_kw={"height_ratios": [1.6, 0.28 * len(rows) + 0.6]})
    _style(top)
    top.plot(actual.index, actual.rolling(smooth, min_periods=1).mean(), color=INK, linewidth=1.4)
    top.set_ylabel("P&I / day", fontsize=8, color=INK_2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    styles = [("alarm", "triggered", dict(marker="v", s=36, color=INK_2), "KSWIN alarm"),
              ("update", "triggered", dict(marker="|", s=90, color=COLORS["triggered"], linewidths=2), "triggered update"),
              ("update", "matched_budget", dict(marker="x", s=30, color=COLORS["matched_budget"], linewidths=1.5),
               "matched-budget update")]
    for kind, cond, kw, label in styles:
        e = events[(events.kind == kind) & (events.condition == cond)]
        if kind == "update":
            e = e[e["trained"].astype(bool)]
        y = [rows.index((m, s)) for m, s in zip(e["model"], e["seed"])]
        ax.scatter(e["t"], y, label=label, zorder=3, **kw)
    ax.set_yticks(range(len(rows)), [f"{m} s{s}" for m, s in rows], fontsize=7)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    _month_ticks(ax, ds, lo, hi)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
