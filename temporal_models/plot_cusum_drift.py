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

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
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

    ax.set_xlabel("Stream Days (Sep 1 – May 31)", fontweight="bold")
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



if __name__ == "__main__": 

    ds = data_io.load_dataset()

    time_now = dt.datetime.now().isoformat(timespec="seconds") 
    filename = f'cusum_figure' + str(time_now)
    save_path = f'results/{filename}'

    fig, ax = plot_cusum_trajectory(ds, save_path=save_path)