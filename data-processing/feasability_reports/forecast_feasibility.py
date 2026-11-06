#!/usr/bin/env python3
"""
forecast_feasibility.py -- feasibility checks for forecasting seasonal ICU demand
from MIMIC-III (date-shifted, composite year).

Reads only four raw tables (.csv or .csv.gz, any column-name case):
    ADMISSIONS, ICUSTAYS, DIAGNOSES_ICD, PATIENTS

Usage:
    python data-processing/forecast_feasibility.py --mimic-dir /home/wgirard/Documents/physionet.org/files/mimiciii/1.4/ --out results/feas_out

What it produces (in --out):
    summary.md                      all tables, ready to read
    fig1_composite_series.png       daily composite-year series, all years vs MetaVision, indexed to summer = 100
    fig2_date_shift_checks.png      holiday sharpness (how exact is "approximate seasonality"?) + weekday profile
    fig3_degradation_proxy.png      monthly 7-day-ahead error: static / monthly / KSWIN-triggered / persistence
    fig4_kswin_alarms.png           KSWIN alarms on each series vs a shuffled-order control
    fig5_mortality_decomposition.png  what drives the summer->winter mortality rise
    series_*.csv, degradation_monthly.csv, kswin_grid.csv, mortality_*.csv

Design notes
------------
* Composite year. Each patient's dates are shifted separately; season and weekday are kept,
  the year is not. Stays are pooled into one year by ISO week x weekday (364 "slots",
  slot 0 = Monday of ISO week 22, ~June 1). Pooling by ISO week rather than calendar date
  keeps the weekday cycle intact; pooling by month-day would average it away.
  ISO week 53 (about 1 year in 6) is dropped; folding it into week 52 would double-count late December.
* Counts are ~12x (all years) or ~4x (MetaVision) one real ICU, so the series are smoother
  than any single hospital's.
* Degradation proxy uses a ridge model on 14 daily lags + target weekday, forecasting 7 days
  ahead. It is a stand-in for the LSTM, not a result: it shows whether a summer-trained
  forecaster loses accuracy in winter and whether refitting gets it back.
* Label delay is ignored in the proxy (P&I/respiratory flags really arrive at discharge).
"""
import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.linear_model import Ridge

# ----------------------------------------------------------------------------- constants
SUMMER = {6, 7, 8}
FLU = {12, 1, 2}
MONTH_ABBR = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
N_SLOTS = 364
LAGS, H = 14, 7                 # 14 daily lags, forecast 7 days ahead
REFIT_WINDOW = 90               # days of recent targets used when refitting
COOLDOWN = 14                   # days after a triggered refit during which alarms are ignored
KSWIN_GRID = [(30, 7), (60, 14), (90, 14), (90, 30)]   # (window_size, stat_size)
KSWIN_DEFAULT = (60, 14)
KSWIN_ALPHA = 0.005
N_SHUFFLES = 30

TARGETS = {
    "pi_adm": "P&I ICU admissions/day",
    "resp_adm": "Respiratory ICU admissions/day (ICD-9 460-519)",
    "census": "ICU census (patients in ICU at noon)",
    "deaths": "In-hospital deaths of ICU patients/day",
}
ERAS = {"all": "All years (2001-2012)", "mv": "MetaVision only (2008-2012)"}

CHAPTERS = [  # primary-diagnosis groups for the mortality split (P&I is taken out first)
    (1, 139, "Infectious incl. sepsis"),
    (140, 239, "Neoplasms"),
    (240, 279, "Endocrine/metabolic"),
    (390, 459, "Circulatory"),
    (460, 519, "Respiratory (non-P&I)"),
    (520, 579, "Digestive"),
    (580, 629, "Genitourinary"),
    (800, 999, "Injury/poisoning"),
]


# ----------------------------------------------------------------------------- composite calendar
def _slot_reference():
    out = []
    for rel in range(52):
        wk = (rel + 21) % 52 + 1          # rel 0 -> ISO week 22
        yr = 2001 if wk >= 22 else 2002
        for wd in range(1, 8):
            out.append(date.fromisocalendar(yr, wk, wd))
    return pd.to_datetime(out)


SLOT_DATES = _slot_reference()
SLOT_MONTH = SLOT_DATES.month.to_numpy()
PRE_END = int(np.argmax(SLOT_MONTH == 9))          # first September slot: pre-train | stream
MONTH_STARTS = [i for i in range(N_SLOTS) if i > 0 and SLOT_MONTH[i] != SLOT_MONTH[i - 1]]  # skip the few late-May slots at 0


def slot_index(ts):
    """ISO-week x weekday composite slot (0..363) for a Series of timestamps (NaT dropped)."""
    ts = pd.to_datetime(pd.Series(ts)).dropna()
    if ts.empty:
        return np.array([], dtype=int)
    iso = ts.dt.isocalendar()
    week = iso["week"].astype(int).to_numpy()
    wd = iso["day"].astype(int).to_numpy() - 1
    keep = week <= 52   # drop ISO week 53: folding it into week 52 would double-count late December
    return ((week[keep] - 22) % 52) * 7 + wd[keep]


def calendar_index(ts):
    """Calendar-date composite day (0..364, 0 = June 1); Feb 29 -> Feb 28."""
    ts = pd.to_datetime(pd.Series(ts)).dropna()
    m = ts.dt.month.to_numpy()
    d = ts.dt.day.to_numpy()
    d = np.where((m == 2) & (d == 29), 28, d)
    ref = pd.to_datetime(pd.DataFrame({"year": np.where(m >= 6, 2001, 2002), "month": m, "day": d}))
    return (ref - pd.Timestamp("2001-06-01")).dt.days.to_numpy()


def month_ticks(ax):
    ax.set_xticks(MONTH_STARTS)
    ax.set_xticklabels([MONTH_ABBR[SLOT_MONTH[i]] for i in MONTH_STARTS], fontsize=8)
    ax.set_xlim(0, N_SLOTS - 1)


def shade_seasons(ax):
    for months, color in ((SUMMER, "#f3d9a4"), (FLU, "#b9d3ee")):
        idx = np.where(np.isin(SLOT_MONTH, list(months)))[0]
        if len(idx):
            ax.axvspan(idx.min(), idx.max(), color=color, alpha=0.35, lw=0)


# ----------------------------------------------------------------------------- loading
def _find(d: Path, name: str) -> Path:
    for p in d.iterdir():
        if p.name.upper() in (f"{name}.CSV", f"{name}.CSV.GZ"):
            return p
    raise FileNotFoundError(f"{name}.csv(.gz) not found in {d}")


def _read(d, name, cols, dates=()):
    df = pd.read_csv(_find(d, name), usecols=lambda c: c.upper() in cols, low_memory=False)
    df.columns = df.columns.str.upper()
    for c in dates:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load(mimic_dir: Path):
    adm = _read(mimic_dir, "ADMISSIONS",
                {"SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "DEATHTIME", "ADMISSION_TYPE",
                 "HOSPITAL_EXPIRE_FLAG"},
                ("ADMITTIME", "DISCHTIME", "DEATHTIME"))
    icu = _read(mimic_dir, "ICUSTAYS",
                {"SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "DBSOURCE", "FIRST_CAREUNIT", "LAST_CAREUNIT",
                 "FIRST_WARDID", "LAST_WARDID", "INTIME", "OUTTIME", "LOS"},
                ("INTIME", "OUTTIME"))
    pat = _read(mimic_dir, "PATIENTS", {"SUBJECT_ID", "DOB"}, ("DOB",))
    dx = _read(mimic_dir, "DIAGNOSES_ICD", {"HADM_ID", "SEQ_NUM", "ICD9_CODE"})
    return adm, icu, pat, dx


def diagnosis_flags(dx):
    code = dx["ICD9_CODE"].astype(str).str.strip()
    num3 = pd.to_numeric(code.str[:3].where(code.str[0].str.isdigit()), errors="coerce")
    d = dx.assign(num3=num3)
    d["pi"] = num3.isin(list(range(480, 489)) + [466])
    d["resp"] = num3.between(460, 519)
    # P&I subtype, most specific first: influenza > viral pneumonia > bacterial > unspecified > bronchitis
    sub = np.select(
        [num3.isin([487, 488]), num3.eq(480), num3.isin([481, 482, 483]), num3.isin([484, 485, 486]), num3.eq(466)],
        [1, 2, 3, 4, 5], default=99)
    d["pi_sub"] = sub
    flags = d.groupby("HADM_ID").agg(pi=("pi", "any"), resp=("resp", "any"), pi_sub=("pi_sub", "min"))
    names = {1: "Influenza (487-488)", 2: "Viral pneumonia (480)", 3: "Bacterial pneumonia (481-483)",
             4: "Unspecified pneumonia (484-486)", 5: "Acute bronchitis (466)", 99: None}
    flags["pi_sub"] = flags["pi_sub"].map(names)

    prim = d[pd.to_numeric(d["SEQ_NUM"], errors="coerce") == 1].drop_duplicates("HADM_ID").set_index("HADM_ID")["num3"]
    chap = pd.Series("Other", index=prim.index, dtype=object)
    for lo, hi, name in CHAPTERS:
        chap[prim.between(lo, hi)] = name
    flags = flags.join(chap.rename("chapter"), how="left")
    flags["chapter"] = flags["chapter"].fillna("Other")
    return flags


def build_tables(adm, icu, pat, dx):
    flags = diagnosis_flags(dx)
    st = icu.merge(pat, on="SUBJECT_ID", how="left").merge(adm, on=["SUBJECT_ID", "HADM_ID"], how="left")
    st["AGE"] = st["INTIME"].dt.year - st["DOB"].dt.year
    st = st[(st["AGE"] >= 18) & st["INTIME"].notna() & st["OUTTIME"].notna()].copy()
    st = st.merge(flags, left_on="HADM_ID", right_index=True, how="left")
    st[["pi", "resp"]] = st[["pi", "resp"]].fillna(False).astype(bool)
    st["chapter"] = st["chapter"].fillna("Other")
    st["DBSOURCE"] = st["DBSOURCE"].astype(str).str.lower()
    st = st.sort_values("INTIME")

    n_icu = st.groupby("HADM_ID")["ICUSTAY_ID"].transform("count")
    st["n_icu_in_hadm"] = n_icu
    hadm = st.drop_duplicates("HADM_ID", keep="first").copy()   # first ICU stay per admission
    return st, hadm


# ----------------------------------------------------------------------------- series
def census_series(s):
    first = s["INTIME"].dt.floor("D") + pd.Timedelta(hours=12)
    first = first.where(first >= s["INTIME"], first + pd.Timedelta(days=1))
    n = ((s["OUTTIME"] - first).dt.total_seconds() // 86400 + 1).fillna(0).clip(lower=0, upper=365).astype(int).to_numpy()
    if n.sum() == 0:
        return np.zeros(N_SLOTS)
    starts = np.repeat(first.to_numpy(), n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    days = pd.Series(starts + offs.astype("timedelta64[D]"))
    return np.bincount(slot_index(days), minlength=N_SLOTS).astype(float)


def build_series(st, hadm, era):
    s = st if era == "all" else st[st["DBSOURCE"] == "metavision"]
    h = hadm if era == "all" else hadm[hadm["DBSOURCE"] == "metavision"]
    died = h[h["HOSPITAL_EXPIRE_FLAG"] == 1]
    death_time = died["DEATHTIME"].fillna(died["DISCHTIME"])
    return {
        "pi_adm": np.bincount(slot_index(s.loc[s["pi"], "INTIME"]), minlength=N_SLOTS).astype(float),
        "resp_adm": np.bincount(slot_index(s.loc[s["resp"], "INTIME"]), minlength=N_SLOTS).astype(float),
        "census": census_series(s),
        "deaths": np.bincount(slot_index(death_time), minlength=N_SLOTS).astype(float),
    }, len(s)


def signal_to_noise(y):
    sm, wm = np.isin(SLOT_MONTH, list(SUMMER)), np.isin(SLOT_MONTH, list(FLU))
    s, w = y[sm], y[wm]
    wk = y.reshape(52, 7).sum(1)
    wk_month = SLOT_MONTH[np.arange(52) * 7 + 3]
    ws, ww = wk[np.isin(wk_month, list(SUMMER))], wk[np.isin(wk_month, list(FLU))]
    sd_d, sd_w = s.std(ddof=1), ws.std(ddof=1)
    return {
        "summer_mean_day": s.mean(),
        "winter_mean_day": w.mean(),
        "winter_vs_summer_pct": 100 * (w.mean() / s.mean() - 1) if s.mean() else np.nan,
        "snr_daily": (w.mean() - s.mean()) / sd_d if sd_d else np.nan,
        "snr_weekly": (ww.mean() - ws.mean()) / sd_w if sd_w else np.nan,
        "summer_sd_over_poisson": sd_d / np.sqrt(s.mean()) if s.mean() else np.nan,
    }


# ----------------------------------------------------------------------------- KSWIN
class KSWIN:
    """Minimal KSWIN (Raab et al. 2020), same rule as river's: drift if p <= alpha and D > 0.1."""

    def __init__(self, alpha=KSWIN_ALPHA, window_size=60, stat_size=14, seed=0):
        assert window_size >= 2 * stat_size
        self.alpha, self.ws, self.ss = alpha, window_size, stat_size
        self.rng = np.random.default_rng(seed)
        self.w = []

    def update(self, x):
        self.w.append(float(x))
        if len(self.w) > self.ws:
            self.w.pop(0)
        if len(self.w) < self.ws:
            return False
        arr = np.asarray(self.w)
        recent, older = arr[-self.ss:], arr[:-self.ss]
        d, p = ks_2samp(self.rng.choice(older, self.ss, replace=False), recent, method="asymp")
        if p <= self.alpha and d > 0.1:
            self.w = self.w[-self.ss:]
            return True
        return False


def kswin_alarms(seq, ws, ss, seed=0):
    k = KSWIN(window_size=ws, stat_size=ss, seed=seed)
    return [i for i, v in enumerate(seq) if k.update(v)]


def kswin_grid(y, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for ws, ss in KSWIN_GRID:
        al = kswin_alarms(y, ws, ss, seed)
        stream_al = [a for a in al if a >= PRE_END]
        ctrl = []
        for r in range(N_SHUFFLES):
            seq = np.concatenate([y[:PRE_END], rng.permutation(y[PRE_END:])])
            ctrl.append(sum(a >= PRE_END for a in kswin_alarms(seq, ws, ss, seed + r + 1)))
        rows.append({
            "window": ws, "stat": ss,
            "alarms_pretrain": len(al) - len(stream_al),
            "alarms_stream": len(stream_al),
            "alarms_dec_feb": sum(SLOT_MONTH[a] in FLU for a in stream_al),
            "first_stream_alarm": SLOT_DATES[stream_al[0]].strftime("%b %d") if stream_al else "-",
            "shuffled_mean": np.mean(ctrl),
            "shuffled_p95": np.percentile(ctrl, 95),
        })
    return rows


# ----------------------------------------------------------------------------- degradation proxy
def _x(y, t):
    wd = np.zeros(7)
    wd[(t + H) % 7] = 1
    return np.concatenate([y[t - LAGS + 1:t + 1], wd])


def _fit(y, taus):
    taus = [t for t in taus if t - H >= LAGS - 1]
    X = np.array([_x(y, t - H) for t in taus])
    return Ridge(alpha=1.0).fit(X, y[taus])


def degradation_proxy(y, seed=0):
    pre_taus = list(range(LAGS - 1 + H, PRE_END))
    static = _fit(y, pre_taus)
    periodic, trig = static, static
    ws, ss = KSWIN_DEFAULT
    k = KSWIN(window_size=ws, stat_size=ss, seed=seed)
    for v in y[:PRE_END - H]:          # warm up on data seen before the stream starts
        k.update(v)
    cool, n_per, n_trig, trig_at = 0, 0, 0, []
    rows = []
    for tau in range(PRE_END, N_SLOTS):
        t = tau - H                        # "now": inputs up to t are known
        recent = range(max(LAGS - 1 + H, t - REFIT_WINDOW + 1), t + 1)
        if SLOT_MONTH[t] != SLOT_MONTH[t - 1]:
            periodic, n_per = _fit(y, recent), n_per + 1
        alarm = k.update(y[t])
        if cool > 0:
            cool -= 1
        elif alarm:
            trig, n_trig, cool = _fit(y, recent), n_trig + 1, COOLDOWN
            trig_at.append(t)
        x = _x(y, t)[None, :]
        preds = {"static": static.predict(x)[0], "monthly": periodic.predict(x)[0],
                 "triggered": trig.predict(x)[0], "persistence": y[t]}
        for m, p in preds.items():
            rows.append({"tau": tau, "month": SLOT_MONTH[tau], "model": m, "abs_err": abs(p - y[tau])})
    df = pd.DataFrame(rows)
    return df, n_per, n_trig, trig_at


# ----------------------------------------------------------------------------- mortality decomposition
def kitagawa(df, group_col):
    """Split the winter-minus-summer change in mortality into case-mix and within-group rate parts."""
    d = df[df["season"].isin(["summer", "winter"])]
    tot = d.groupby("season")["died"].agg(["mean", "size"])
    m_bar = tot["mean"].mean()          # average overall mortality across the two seasons
    rows = []
    for g, gd in d.groupby(group_col):
        r = {"group": g}
        for s in ("summer", "winter"):
            x = gd[gd["season"] == s]["died"]
            r[f"n_{s}"] = len(x)
            r[f"share_{s}"] = len(x) / tot.loc[s, "size"]
            r[f"mort_{s}"] = x.mean() if len(x) else np.nan
        # centred mix term: shares are zero-sum, so weight each share change by how far the group's
        # mortality sits from the overall average; per-group values are then readable and still sum
        # to the total case-mix effect
        r["mix_pts"] = 100 * (r["share_winter"] - r["share_summer"]) * (
            np.nanmean([r["mort_summer"], r["mort_winter"]]) - m_bar)
        r["rate_pts"] = 100 * (r["mort_winter"] - r["mort_summer"]) * (r["share_summer"] + r["share_winter"]) / 2
        tab = pd.crosstab(gd["season"], gd["died"])
        r["p_rate"] = chi2_contingency(tab)[1] if tab.shape == (2, 2) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows).fillna({"mix_pts": 0, "rate_pts": 0})
    out["total_pts"] = out["mix_pts"] + out["rate_pts"]
    overall = {"mort_summer": tot.loc["summer", "mean"], "mort_winter": tot.loc["winter", "mean"],
               "n_summer": int(tot.loc["summer", "size"]), "n_winter": int(tot.loc["winter", "size"]),
               "p": chi2_contingency(pd.crosstab(d["season"], d["died"]))[1]}
    return out.sort_values("total_pts", ascending=False), overall


def mortality_frames(hadm):
    h = hadm.copy()
    m = h["INTIME"].dt.month
    h["season"] = np.where(m.isin(SUMMER), "summer", np.where(m.isin(FLU), "winter", "other"))
    h["died"] = (h["HOSPITAL_EXPIRE_FLAG"] == 1).astype(int)
    h["pi_group"] = np.where(h["pi"], "P&I", "non-P&I")
    h["dx_group"] = np.where(h["pi"], "P&I (any position)", h["chapter"])
    bench = h[(h["n_icu_in_hadm"] == 1) & (h["FIRST_CAREUNIT"] == h["LAST_CAREUNIT"])
              & (h["FIRST_WARDID"] == h["LAST_WARDID"]) & (h["LOS"] >= 2)]
    return {"all adult ICU admissions": h, "benchmark-like (1 stay, no transfer, LOS>=48h)": bench}


# ----------------------------------------------------------------------------- reporting helpers
def md_table(df, floatfmt=".3f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else format(v, floatfmt)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def roll(y, k=7):
    return pd.Series(np.concatenate([y[-k:], y, y[:k]])).rolling(k, center=True).mean().to_numpy()[k:-k]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-dir", required=True, type=Path)
    ap.add_argument("--out", default="feas_out", type=Path)
    ap.add_argument("--seed", default=0, type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    print("Loading tables...")
    adm, icu, pat, dx = load(a.mimic_dir)
    st, hadm = build_tables(adm, icu, pat, dx)
    md = ["# Forecasting feasibility: seasonal ICU demand in MIMIC-III", ""]
    md += [f"Adult ICU stays: {len(st):,} ({(st['DBSOURCE'] == 'metavision').sum():,} MetaVision). "
           f"Admissions with an ICU stay: {len(hadm):,}. P&I share of stays: {st['pi'].mean():.1%}. "
           f"Composite year = 364 slots (ISO week x weekday); pre-train = slots before "
           f"{SLOT_DATES[PRE_END]:%b %d}, stream = {SLOT_DATES[PRE_END]:%b %d} to {SLOT_DATES[-1]:%b %d}.", ""]

    # ---------------- 1. series + signal-to-noise
    print("Building series...")
    series, snr_rows = {}, []
    for era in ERAS:
        series[era], n = build_series(st, hadm, era)
        pd.DataFrame({"slot": range(N_SLOTS), "ref_date": SLOT_DATES.strftime("%m-%d"), **series[era]}) \
            .to_csv(a.out / f"series_{era}.csv", index=False)
        for k, y in series[era].items():
            snr_rows.append({"era": era, "target": k, **signal_to_noise(y)})
    snr = pd.DataFrame(snr_rows)
    md += ["## 1. Seasonal signal vs. day-to-day noise", "",
           "SNR = (winter mean - summer mean) / summer SD. Winter = Dec-Feb, summer = Jun-Aug. "
           "`summer_sd_over_poisson` near 1 means the summer series is about as noisy as pure counting noise "
           "(above 1 = extra variation, e.g. weekday cycle; census is autocorrelated, so read it separately).", "",
           md_table(snr, ".2f"), ""]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (k, label) in zip(axes.flat, TARGETS.items()):
        shade_seasons(ax)
        for era, c in (("all", "#1f4e79"), ("mv", "#c55a11")):
            y = series[era][k]
            base = y[np.isin(SLOT_MONTH, list(SUMMER))].mean() or 1
            ax.plot(100 * y / base, color=c, alpha=0.18, lw=0.7)
            ax.plot(100 * roll(y) / base, color=c, lw=1.8, label=f"{ERAS[era]} (7-day mean)")
        ax.axhline(100, color="grey", lw=0.6, ls=":")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Index, summer mean = 100", fontsize=8)
        month_ticks(ax)
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Composite-year daily series (shaded: Jun-Aug pre-train, Dec-Feb flu season)", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out / "fig1_composite_series.png", dpi=150)
    plt.close(fig)

    # ---------------- 2. date-shift checks
    print("Date-shift checks...")
    el = adm[adm["ADMISSION_TYPE"].astype(str).str.upper() == "ELECTIVE"]
    cal = np.bincount(calendar_index(el["ADMITTIME"]), minlength=365).astype(float)
    def cidx(m, d):
        return (pd.Timestamp(2001 if m >= 6 else 2002, m, d) - pd.Timestamp("2001-06-01")).days
    hol_rows = []
    for name, (m, d), ctrl in (("Dec 25", (12, 25), [(12, 11, 12, 18), (1, 8, 1, 15)]),
                               ("Jan 1", (1, 1), [(12, 11, 12, 18), (1, 8, 1, 15)]),
                               ("Jul 4", (7, 4), [(6, 20, 6, 27), (7, 11, 7, 18)])):
        base = np.concatenate([cal[cidx(m1, d1):cidx(m2, d2) + 1] for m1, d1, m2, d2 in ctrl]).mean()
        hol_rows.append({"holiday": name, "elective_on_day": cal[cidx(m, d)], "control_mean": base,
                         "ratio": cal[cidx(m, d)] / base if base else np.nan})
    hol = pd.DataFrame(hol_rows)
    wd_share = el["ADMITTIME"].dt.dayofweek.value_counts(normalize=True).sort_index()
    md += ["## 2. How exact is the date shifting?", "",
           "Elective admissions nearly stop on fixed-date holidays. If shifted dates kept the exact calendar day, "
           "the composite shows a sharp dip on Dec 25 / Jan 1 / Jul 4 (ratio well below 1). A ratio near 1 means "
           "the shift smears dates by days to weeks, which limits how fine a forecast horizon is meaningful.", "",
           md_table(hol, ".2f"), "",
           "Elective admissions by real weekday (Mon..Sun), which the shift preserves: "
           + ", ".join(f"{x:.1%}" for x in wd_share.reindex(range(7), fill_value=0)), ""]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw={"width_ratios": [2, 1.2, 1]})
    lo, hi = cidx(12, 1), cidx(1, 20)
    axes[0].bar(range(lo, hi + 1), cal[lo:hi + 1], color="#1f4e79", width=0.9)
    for m, d in ((12, 25), (1, 1)):
        axes[0].axvline(cidx(m, d), color="#c00000", ls="--", lw=1)
    ticks = [cidx(12, 1), cidx(12, 15), cidx(12, 25), cidx(1, 1), cidx(1, 15)]
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels(["Dec 1", "Dec 15", "Dec 25", "Jan 1", "Jan 15"], fontsize=8)
    axes[0].set_title("Elective admissions by shifted calendar day (Dec-Jan)", fontsize=9)
    lo, hi = cidx(6, 20), cidx(7, 18)
    axes[1].bar(range(lo, hi + 1), cal[lo:hi + 1], color="#1f4e79", width=0.9)
    axes[1].axvline(cidx(7, 4), color="#c00000", ls="--", lw=1)
    axes[1].set_xticks([cidx(6, 20), cidx(7, 4), cidx(7, 18)])
    axes[1].set_xticklabels(["Jun 20", "Jul 4", "Jul 18"], fontsize=8)
    axes[1].set_title("Around Jul 4", fontsize=9)
    axes[2].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd_share.reindex(range(7), fill_value=0).values,
                color="#c55a11")
    axes[2].set_title("Elective admissions by weekday", fontsize=9)
    axes[2].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "fig2_date_shift_checks.png", dpi=150)
    plt.close(fig)

    # ---------------- 3. degradation proxy
    print("Degradation proxy...")
    deg_rows, deg_sum, trig_marks = [], [], {}
    for era in ERAS:
        for k, y in series[era].items():
            df, n_per, n_trig, trig_at = degradation_proxy(y, a.seed)
            df["era"], df["target"] = era, k
            deg_rows.append(df)
            if era == "all":
                trig_marks[k] = trig_at
            mean_y = y[PRE_END:].mean() or 1
            g = df.groupby("model")
            win = df[df["month"].isin(FLU)].groupby("model")["abs_err"].mean()
            fall = df[df["month"].isin({9, 10})].groupby("model")["abs_err"].mean()
            deg_sum.append({
                "era": era, "target": k,
                "MAE% static": 100 * g["abs_err"].mean()["static"] / mean_y,
                "MAE% monthly": 100 * g["abs_err"].mean()["monthly"] / mean_y,
                "MAE% triggered": 100 * g["abs_err"].mean()["triggered"] / mean_y,
                "MAE% persistence": 100 * g["abs_err"].mean()["persistence"] / mean_y,
                "static winter/Sep-Oct MAE": win["static"] / fall["static"] if fall["static"] else np.nan,
                "refits monthly": n_per, "refits triggered": n_trig,
            })
    deg = pd.concat(deg_rows)
    monthly = deg.groupby(["era", "target", "model", "month"])["abs_err"].mean().reset_index()
    monthly.to_csv(a.out / "degradation_monthly.csv", index=False)
    md += ["## 3. Degradation proxy (ridge stand-in for the LSTM, 7-day-ahead)", "",
           "MAE% = stream MAE as % of the stream mean. `static winter/Sep-Oct MAE` > 1 means a summer-trained "
           "model gets worse in flu season, i.e. there is something for retraining to recover. Persistence "
           "(same weekday last week) is the bar any model must beat. Triggered = refit on the last "
           f"{REFIT_WINDOW} days when KSWIN {KSWIN_DEFAULT} fires on the input series, {COOLDOWN}-day cooldown.", "",
           md_table(pd.DataFrame(deg_sum), ".2f"), ""]

    order = [9, 10, 11, 12, 1, 2, 3, 4, 5]
    colors = {"static": "#7f7f7f", "monthly": "#1f4e79", "triggered": "#c00000", "persistence": "#bfbfbf"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (k, label) in zip(axes.flat, TARGETS.items()):
        sub = monthly[(monthly["era"] == "all") & (monthly["target"] == k)]
        for m, c in colors.items():
            s = sub[sub["model"] == m].set_index("month")["abs_err"].reindex(order)
            ax.plot(range(len(order)), s.values, marker="o", ms=3, color=c, label=m,
                    ls="--" if m == "persistence" else "-")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([MONTH_ABBR[m] for m in order], fontsize=8)
        ax.axvspan(2.5, 5.5, color="#b9d3ee", alpha=0.35, lw=0)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("MAE (composite units)", fontsize=8)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Monthly 7-day-ahead error, all years (shaded: Dec-Feb)", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out / "fig3_degradation_proxy.png", dpi=150)
    plt.close(fig)

    # ---------------- 4. KSWIN on the series
    print("KSWIN grid (with shuffled controls)...")
    ks_rows = []
    for era in ERAS:
        for k, y in series[era].items():
            for r in kswin_grid(y, a.seed):
                ks_rows.append({"era": era, "target": k, **r})
    ks = pd.DataFrame(ks_rows)
    ks.to_csv(a.out / "kswin_grid.csv", index=False)
    md += ["## 4. KSWIN on the daily series", "",
           f"alpha = {KSWIN_ALPHA}; window and stat size in days. Control = stream order shuffled "
           f"({N_SHUFFLES} runs), pre-train untouched. Seasonal drift should give alarms clustered near "
           "onset/offset, and ideally more stream alarms than the shuffled 95th percentile.", "",
           md_table(ks, ".1f"), ""]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    ws, ss = KSWIN_DEFAULT
    for ax, (k, label) in zip(axes.flat, TARGETS.items()):
        y = series["all"][k]
        shade_seasons(ax)
        ax.plot(y, color="#1f4e79", lw=0.6, alpha=0.5)
        ax.plot(roll(y), color="#1f4e79", lw=1.6)
        for i in kswin_alarms(y, ws, ss, a.seed):
            ax.axvline(i, color="#c00000", lw=0.9, alpha=0.8)
        ax.axvline(PRE_END, color="black", lw=1, ls=":")
        row = ks[(ks.era == "all") & (ks.target == k) & (ks.window == ws) & (ks.stat == ss)].iloc[0]
        ax.set_title(f"{label}\nstream alarms {row.alarms_stream} vs shuffled mean {row.shuffled_mean:.1f}",
                     fontsize=9)
        month_ticks(ax)
    fig.suptitle(f"KSWIN alarms (red), window {ws}, stat {ss}; dotted line = stream start; all years",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out / "fig4_kswin_alarms.png", dpi=150)
    plt.close(fig)

    # ---------------- 5. mortality decomposition
    print("Mortality decomposition...")
    md += ["## 5. What drives the summer -> winter mortality rise?", "",
           "Kitagawa split: `mix_pts` = change from the group's share of admissions, `rate_pts` = change from the "
           "group's own mortality. Both in percentage points of overall mortality; they sum to the total change. "
           "Groups below the P&I line are by *primary* diagnosis among non-P&I admissions. Season by ICU admission month. "
           "`mix_pts` is centred on average mortality: a group gaining share adds to the rise only if its mortality "
           "is above average. Small groups are noisy; check `p_rate` and the n columns before reading a bar.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, (name, h) in zip(axes, mortality_frames(hadm).items()):
        coarse, ov = kitagawa(h, "pi_group")
        fine, _ = kitagawa(h, "dx_group")
        coarse.to_csv(a.out / f"mortality_coarse_{'bench' if 'bench' in name else 'all'}.csv", index=False)
        fine.to_csv(a.out / f"mortality_fine_{'bench' if 'bench' in name else 'all'}.csv", index=False)
        md += [f"### Cohort: {name}", "",
               f"Overall mortality summer {ov['mort_summer']:.3f} (n={ov['n_summer']:,}) vs winter "
               f"{ov['mort_winter']:.3f} (n={ov['n_winter']:,}); change "
               f"{100 * (ov['mort_winter'] - ov['mort_summer']):+.2f} pts; chi-square p = {ov['p']:.2g}. "
               f"Of this, case mix = {fine['mix_pts'].sum():+.2f} pts and within-group mortality = "
               f"{fine['rate_pts'].sum():+.2f} pts (fine grouping).", "",
               md_table(coarse, ".3f"), "", md_table(fine, ".3f"), ""]
        pi = h[h["pi"] & h["season"].isin(["summer", "winter"])]
        sub = pi.groupby(["pi_sub", "season"])["died"].agg(["size", "mean"]).unstack("season")
        sub.columns = [f"{b}_{a}".replace("size", "n").replace("mean", "mort") for a, b in sub.columns]
        md += ["P&I admissions by most specific code (tests the viral-vs-bacterial idea):", "",
               md_table(sub.reset_index().rename(columns={"pi_sub": "subtype"}), ".3f"), ""]
        f = fine.set_index("group")[["mix_pts", "rate_pts"]].iloc[::-1]
        yy = np.arange(len(f))
        ax.barh(yy - 0.2, f["mix_pts"], 0.4, color="#c55a11", label="case mix")
        ax.barh(yy + 0.2, f["rate_pts"], 0.4, color="#1f4e79", label="within-group mortality")
        ax.set_yticks(yy)
        ax.set_yticklabels(f.index, fontsize=8)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlabel("Contribution to winter-minus-summer mortality (pts)", fontsize=8)
        ax.set_title(f"{name}\n{100 * ov['mort_summer']:.1f}% -> {100 * ov['mort_winter']:.1f}%", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out / "fig5_mortality_decomposition.png", dpi=150)
    plt.close(fig)

    md += ["## Caveats to carry into the report", "",
           "- Composite year: ~12 seasons (all years) or ~4 (MetaVision) pooled; single-season severity is not recoverable.",
           "- Series are ~12x / ~4x denser than one real ICU, so smoother than a real hospital's.",
           "- Order across patients within a slot is arbitrary; forecasts are about the pooled seasonal profile.",
           "- P&I and respiratory flags come from discharge ICD codes: in a live system these counts arrive late.",
           "- Degradation proxy is a linear stand-in; the LSTM may degrade more or less.",
           "- KSWIN p-values on integer counts are approximate (ties)."]
    (a.out / "summary.md").write_text("\n".join(md))
    print(f"Done. Outputs in {a.out.resolve()}")


if __name__ == "__main__":
    main()
