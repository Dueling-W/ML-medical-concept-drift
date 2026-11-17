"""
Tests for io_external.py (ILINet): MMWR / ISO calendar by hand, the saved Region 1 file, the
climatology on real data, and broken inputs that must be rejected.

    python data-processing/pi_dataset/tests/test_io_external.py
"""
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import io_external as io  # noqa: E402


def run_tests():
    results = {"PASS": 0, "FAIL": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    def raises(fn, what):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"expected ValueError: {what}")

    real = io.load_ilinet(config.ILINET_CSV)

    def broken_csv(edit):
        """Real CSV with one edit applied -> path of a temp copy."""
        df = pd.read_csv(config.ILINET_CSV, comment="#")
        df = edit(df)
        f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()
        return f.name

    # ------------------------------------------------------------------ calendar
    def t_mmwr_start():
        # CDC MMWR calendars: week 1 starts on these Sundays; 2003 and 2008 have 53 weeks
        for (y, w), want in {(2001, 1): date(2000, 12, 31), (2004, 1): date(2004, 1, 4),
                             (2003, 53): date(2003, 12, 28), (2009, 1): date(2009, 1, 4),
                             (2012, 1): date(2012, 1, 1), (2011, 40): date(2011, 10, 2)}.items():
            got = io.mmwr_week_start(y, w)
            assert got == want, f"MMWR {y}w{w}: got {got}, expected {want}"

    def t_iso_mapping():
        row = lambda ew: real.loc[real["epiweek"] == ew].iloc[0]
        # 2003w53 (Dec 28) shares Mon-Sat with ISO 2004 week 1; 2004 MMWR weeks then run one behind ISO
        for ew, iso in {200353: 1, 200401: 2, 200252: 52, 200901: 2, 201001: 1, 201152: 52}.items():
            assert row(ew)["iso_week"] == iso, f"{ew}: ISO week {row(ew)['iso_week']}, expected {iso}"

    def t_season():
        s = real.set_index("epiweek")["season"]
        assert s[200140] == 2001 and s[200220] == 2001 and s[200240] == 2002 and s[200353] == 2003 and s[201139] == 2010

    # ------------------------------------------------------------------ the saved file
    def t_file():
        assert real["epiweek"].min() == 200140 and real["epiweek"].max() == 201239, "covers seasons 2001-02 .. 2011-12"
        # every week present from 2002w40 on (year-round reporting); 2001-02 has Oct-May only
        full = real[real["epiweek"] >= 200240]
        n_weeks = sum(53 if y in (2003, 2008) else 52 for y in range(2003, 2012)) + 13 + 39
        assert len(full) == n_weeks, f"{len(full)} weeks from 2002w40, expected {n_weeks}"
        assert real["num_providers"].min() > 0 and (real["wili"] > 0).all()

    # ------------------------------------------------------------------ climatology
    def t_clim_shape():
        c = io.ilinet_climatology(real, seasons=(2001, 2011), keep_2009=True, stat="mean")
        assert list(c.index) == list(range(1, 53)) and c["pct_ili"].notna().all()
        assert set(c.loc[21:39, "n_seasons"]) == {10}, "summer (MMWR 21-39): 2002 off-season missing -> 10 seasons"
        assert set(c.loc[list(range(1, 21)) + list(range(40, 53)), "n_seasons"]) == {11}

    def t_clim_hand():
        # ISO week 7 (Feb), 11 seasons by hand from the file
        sel = real[(real["iso_week"] == 7) & real["season"].between(2001, 2011)]["wili"]
        c = io.ilinet_climatology(real, seasons=(2001, 2011), keep_2009=True, stat="median")
        assert len(sel) == 11 and np.isclose(c.loc[7, "pct_ili"], sel.median())

    def t_clim_season_shape():
        c = io.ilinet_climatology(real, seasons=(2001, 2011), keep_2009=False, stat="mean")["pct_ili"]
        summer, winter = c.loc[26:35].mean(), c.loc[[5, 6, 7, 8]].mean()
        assert winter > 4 * summer, f"Feb {winter:.2f} vs Jul-Aug {summer:.2f}"
        assert c.loc[7] == c.max(), "peak in mid-February"

    def t_drop_2009():
        w = io.ilinet_climatology(real, keep_2009=True, stat="mean")
        wo = io.ilinet_climatology(real, keep_2009=False, stat="mean")
        assert w.loc[45, "pct_ili"] > 2 * wo.loc[45, "pct_ili"], "fall wave peaks in ISO week 45"
        assert wo.loc[45, "n_seasons"] == w.loc[45, "n_seasons"] - 1
        assert np.isclose(w.loc[7, "pct_ili"] * 11 - wo.loc[7, "pct_ili"] * 10,
                          real.loc[real["epiweek"] == 201007, "wili"].iloc[0]), "only 2009-10 removed from week 7"

    def t_mv_era():
        c = io.ilinet_climatology(real, seasons=config.ILINET["seasons"]["mv"], keep_2009=True, min_seasons=4)
        assert set(c["n_seasons"]) == {4}

    def t_composite_order():
        c = io.composite_order(io.ilinet_climatology(real))
        assert c.index[0] == config.FIRST_ISO_WEEK and c.index[-1] == config.FIRST_ISO_WEEK - 1 and len(c) == 52

    # ------------------------------------------------------------------ broken inputs
    def t_bad_inputs():
        raises(lambda: io.load_ilinet(broken_csv(lambda d: pd.concat([d, d.iloc[[5]]]))), "duplicate epiweek")
        raises(lambda: io.load_ilinet(broken_csv(lambda d: d.assign(wili=d["wili"].where(d.index != 9)))), "NaN %ILI")
        raises(lambda: io.load_ilinet(broken_csv(lambda d: d.assign(ili=-d["ili"]))), "negative %ILI")
        raises(lambda: io.ilinet_climatology(real, seasons=(2001, 2002)), "2 seasons, summer weeks empty")
        raises(lambda: io.ilinet_climatology(real, stat="max"), "unknown stat")

    for name, fn in list(locals().items()):
        if name.startswith("t_"):
            run(name[2:], fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed")
    return results["FAIL"]


if __name__ == "__main__":
    sys.exit(run_tests())
