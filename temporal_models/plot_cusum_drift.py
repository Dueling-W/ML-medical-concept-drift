import numpy as np
import matplotlib.pyplot as plt
import config_train as cfg
import drift
import datetime as dt
import data_io


def plot_cusum_trajectory(ds, seed=0, save_path="cusum_drift_analysis.pdf"):
    """Plot daily CUSUM statistic S_d = max(S_d+, S_d-) across the Sep-May stream."""
    det, _ = drift.make_detector(ds, seed=seed)
    days = drift.stream_days(ds)

    s_vals = []
    alarm_indices = []
    alarm_info = []
    rearm_spans = []
    rearm_start = None

    for idx, t in enumerate(days):
        t = int(t)
        v = drift.monitor_value(ds, t, mode=cfg.MONITOR, lag=cfg.MONITOR_LAG)
        if v is None:
            s_vals.append(np.nan)
            continue

        was_collecting = det.collecting
        alarm = det.update(v)

        if was_collecting:
            # Accumulators are held at 0 while re-centering mu_0 over rearm_days
            s_d = 0.0
            if not det.collecting and rearm_start is not None:
                rearm_spans.append((rearm_start, idx))
                rearm_start = None
        else:
            # Captures peak S_d > h on the alarm day prior to reset
            s_d = det.last_d
            if alarm:
                alarm_indices.append(idx)
                alarm_info.append((idx, t, det.last_dir, s_d))
                if det.collecting:
                    rearm_start = idx + 1

        s_vals.append(s_d)

    if rearm_start is not None:
        rearm_spans.append((rearm_start, len(days) - 1))

    # Print exact alarm coordinates for the text interpretation
    for i, (idx, orig_t, direction, peak) in enumerate(alarm_info, 1):
        print(f"Alarm {i}: stream day {idx} (origin={orig_t}), dir={direction}, S_d={peak:.2f}")

    # --- Conference-ready figure styling (IEEE single-column width) ---
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, ax = plt.subplots(figsize=(6.9, 4.2), dpi=300)
    x = np.arange(len(days))

    # Shade 28-day re-arming windows lightly so flat S_d = 0 segments are self-explanatory
    for j, (start, end) in enumerate(rearm_spans):
        ax.axvspan(
            start, end,
            color="#95a5a6", alpha=0.16, lw=0,
            label=rf"Re-arm window ($W_{{\mathrm{{rearm}}}}={det.rearm}$)" if j == 0 else None,
        )

    # CUSUM trajectory S_d = max(S_d+, S_d-)
    ax.plot(x, s_vals, color="#1f77b4", lw=1.3, label=r"$S_d = \max(S^+_d, S^-_d)$")

    # Horizontal dotted line: threshold h
    ax.axhline(
        det.h, color="#d62728", linestyle=":", linewidth=1.4,
        label=rf"Threshold $h = {det.h:.1f}$",
    )

    # Vertical dotted lines: alarm days
    for j, a_idx in enumerate(alarm_indices):
        ax.axvline(
            a_idx, color="#2ca02c", linestyle=":", linewidth=1.4,
            label="Drift alarm" if j == 0 else None,
        )

    ax.set_xlabel("Forecast Origins (Aug 31 – May 25)", fontweight="bold")
    ax.set_ylabel(r"$\mathbf{S_d = \max(S^+_d, S^-_d)}$", fontweight="bold")
    ax.set_xlim(0, len(days) - 1)
    ax.set_ylim(0, max(np.nanmax(s_vals), det.h) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")

    fig.suptitle("CUSUM Score over Nine-Month Stream", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f'{save_path}.png', bbox_inches="tight")
    return fig, ax


def regular_plot(ds):
    
    time_now = dt.datetime.now().isoformat(timespec="seconds") 
    filename = f'cusum_figure' + str(time_now)
    save_path = f'results/cusum_figures/{filename}'

    fig, ax = plot_cusum_trajectory(ds, save_path=save_path)


from datetime import date, timedelta
import config_train as cfg
import drift

COMPOSITE_START = date(2001, 5, 28)   # slot 0 = Monday of ISO week 22
DEC_1_ORIGIN = 187                    # (date(2001, 12, 1) - COMPOSITE_START).days


def origin_to_date(orig_t):
    return COMPOSITE_START + timedelta(days=int(orig_t))


def summarize_cusum_run(h, w_rearm, alarm_info):
    """Compute seasonal counts and Dec 1 onset delay from alarm_info."""
    sep_nov = []
    dec_feb = []
    mar_may = []

    for idx, orig_t, direction, peak in alarm_info:
        dt = origin_to_date(orig_t)
        if dt.month in (9, 10, 11):
            sep_nov.append((idx, orig_t, direction, peak, dt))
        elif dt.month in (12, 1, 2):
            dec_feb.append((idx, orig_t, direction, peak, dt))
        elif dt.month in (3, 4, 5):
            mar_may.append((idx, orig_t, direction, peak, dt))

    # First upward winter alarm relative to Dec 1 (origin 183)
    winter_ups = [a for a in dec_feb if a[2] == "up"]
    if winter_ups:
        _, first_orig, _, _, first_dt = winter_ups[0]
        delay_days = int(first_orig) - DEC_1_ORIGIN
        star = "*" if len(sep_nov) > 0 else ""
        onset_str = f"{first_dt.strftime('%b')} {first_dt.day} (+{delay_days}d){star}"
    else:
        onset_str = "None"

    return {
        "h": h,
        "w_rearm": w_rearm,
        "sep_nov": len(sep_nov),
        "dec_feb": len(dec_feb),
        "mar_may": len(mar_may),
        "total": len(alarm_info),
        "onset": onset_str,
    }


def run_cusum_sweep(ds, seed=0):
    rows = []
    for w_rearm in [14, 21, 28]:
        for h in [2.0, 4.0, 6.0, 8.0]:
            cusum_cfg = {"k": 0.5, "h": h, "rearm_days": w_rearm}
            det, _ = drift.make_detector(ds, seed=seed, kind="cusum", cusum_cfg=cusum_cfg)

            alarm_info = []
            for idx, t in enumerate(drift.stream_days(ds)):
                t = int(t)
                v = drift.monitor_value(ds, t, mode=cfg.MONITOR, lag=cfg.MONITOR_LAG)
                if v is not None and det.update(v):
                    alarm_info.append((idx, t, det.last_dir, det.last_d))

            # Print per-config alarm breakdown for quick inspection
            print(f"\n=== h={h:g}, W_rearm={w_rearm} ===")
            for i, (idx, orig_t, direction, peak) in enumerate(alarm_info, 1):
                dt = origin_to_date(orig_t)
                print(
                    f"  Alarm {i}: stream day {idx} (origin={orig_t}, "
                    f"{dt.strftime('%b')} {dt.day}), dir={direction}, S_d={peak:.2f}"
                )

            rows.append(summarize_cusum_run(h, w_rearm, alarm_info))

    # --- Print Obsidian Markdown Table ---
    print("\n| $h$ | $W_{\\text{rearm}}$ | Sep–Nov | Dec–Feb | Mar–May | Total | Onset (Delay) |")
    print("| :-: | :-: | :-: | :-: | :-: | :-: | :-- |")
    for r in rows:
        print(
            f"| {r['h']:g} | {r['w_rearm']} | {r['sep_nov']} | "
            f"{r['dec_feb']} | {r['mar_may']} | {r['total']} | {r['onset']} |"
        )

    # --- Print LaTeX Rows ---
    print("\n% LaTeX table rows:")
    for r in rows:
        print(
            f"{r['h']:g} & {r['w_rearm']} & {r['sep_nov']} & "
            f"{r['dec_feb']} & {r['mar_may']} & {r['total']} & {r['onset']} \\\\"
        )

    return rows




if __name__ == "__main__": 

    ds = data_io.load_dataset(cfg.DATASET_ROOTS[cfg.DATASET_VERSION] / cfg.DATASETS["day1"])
    run_cusum_sweep(ds, seed=0)

    regular_plot(ds)