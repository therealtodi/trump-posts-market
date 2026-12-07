"""Robustness check with Bloomberg futures, around the clock (June to December 2026).

The ETFs of the main analysis trade in US regular hours only, while about three events in four
are published in the evening, at night or at the weekend. Futures trade almost 24 hours a day.
This module repeats the event study on one-minute Bloomberg bars of:

    ES1 Index   E-mini S&P 500 future (front contract)
    TY1 Comdty  10-year US Treasury note future
    DXY Curncy  US dollar index
    CL1 Comdty  WTI crude oil future
    VIX Index   CBOE volatility index (extended trading hours)

Bloomberg keeps about six months of one-minute history, so the check covers 1 June to
4 December 2026. The raw file is licensed and is not redistributed; the code skips this step
when `data/raw/bloomberg_futures_1min.xlsx` is absent, and the resulting tables are committed.

Bloomberg stamps each bar with its START time in the terminal's time zone (Europe/Madrid for
this export); bars are converted to New York time and re-stamped at their END, as in the main data.
"""
import numpy as np
import pandas as pd

from . import analysis as AN
from . import config as C
from . import events as E

PATH = C.DATA_RAW / "bloomberg_futures_1min.xlsx"
NAMES = {"ES1": "S&P 500 future", "TY1": "10y Treasury future", "DXY": "Dollar index",
         "CL1": "WTI oil future", "VIX": "VIX index"}
START, END = "2026-06-01", "2026-12-05"


def load(path=PATH, tz="Europe/Madrid") -> pd.DataFrame:
    """Read the workbook: one sheet per ticker, one month per pair of columns (time, price)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = {}
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        pts = [(r[c], r[c + 1]) for r in rows for c in range(0, len(r) - 1, 3)
               if r[c] is not None and isinstance(r[c + 1], (int, float))]
        s = pd.Series([v for _, v in pts], index=pd.to_datetime([t for t, _ in pts]))
        s = s[~s.index.duplicated()].sort_index()
        idx = s.index.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        s = pd.Series(s.values, index=idx)[idx.notna()]
        s.index = s.index.tz_convert(C.TZ) + pd.Timedelta(minutes=1)     # stamp at bar end, New York
        out[ws.title] = s[~s.index.duplicated()]
    return pd.DataFrame(out).sort_index()


def grids(px: pd.DataFrame) -> dict:
    """Calendar-day grids 00:00-24:00 New York time; Sundays (partial sessions) are dropped."""
    out = {}
    for c in px.columns:
        s = px[c].dropna()
        s = s[s.index.dayofweek < 5]
        out[c] = E.Grid(s, open_min=0, n_min=24 * 60)
    return out


def run(evall: pd.DataFrame, alp_events: pd.DataFrame | None = None):
    """Event tests on futures for all hours, regular hours only and outside regular hours."""
    px = load()
    g = grids(px)
    ev = evall[(evall.ts >= pd.Timestamp(START, tz=C.TZ)) & (evall.ts < pd.Timestamp(END, tz=C.TZ))]
    base = ev[["ts", "action_language", "announce_sim"]].copy()
    r = E.reactions(base, g)
    r = r.dropna(subset=[f"z_ES1_{C.MAIN_HORIZON}"])
    rnd = E.reactions(E.random_times(r, g["ES1"]), g)
    mins = r.ts.dt.hour * 60 + r.ts.dt.minute
    regular = (mins >= 9 * 60 + 30) & (mins < 16 * 60)
    rmins = rnd.ts.dt.hour * 60 + rnd.ts.dt.minute
    rreg = (rmins >= 9 * 60 + 30) & (rmins < 16 * 60)
    # announcement threshold fixed on the full main sample, so groups are defined as in the paper
    q90 = evall["announce_sim"].quantile(0.9)
    r["announce_sim_q"] = q90
    tests = []
    for a in g:
        for label, m, rm in [("all hours", slice(None), slice(None)),
                             ("outside 9:30-16:00", ~regular, ~rreg),
                             ("regular hours", regular, rreg)]:
            t = _tests(r[m] if not isinstance(m, slice) else r, rnd[rm] if not isinstance(rm, slice) else rnd, a, q90)
            t.insert(0, "window", label); t.insert(0, "market", f"{a} ({NAMES.get(a, a)})")
            tests.append(t)
    tests = pd.concat(tests, ignore_index=True)

    check = None
    if alp_events is not None:
        # data validation: 30-minute returns of ES1 vs SPY on the same regular-hours events
        m = r.merge(alp_events[["ts", f"r_SPY_{C.MAIN_HORIZON}"]], on="ts")
        check = {"n_overlap": len(m),
                 "corr_ES1_SPY_30min": float(m[f"r_ES1_{C.MAIN_HORIZON}"].corr(m[f"r_SPY_{C.MAIN_HORIZON}"]))}
    coverage = {"start": str(px.index.min()), "end": str(px.index.max()),
                "minutes": {c: int(px[c].notna().sum()) for c in px},
                "events_all_hours": len(r), "events_outside_regular": int((~regular).sum()),
                "placebo": len(rnd)}
    return tests, check, coverage, r


def _tests(ev, rnd, asset, q90):
    z = f"z_{asset}_{C.MAIN_HORIZON}"
    ev, rnd = ev.dropna(subset=[z]).copy(), rnd.dropna(subset=[z]).copy()
    for d in (ev, rnd):
        d["absz"] = d[z].abs()
        d["large"] = (d["absz"] > C.LARGE_MOVE_Z).astype(float)
    ann = (ev["action_language"] == 1) | (ev["announce_sim"] >= q90)
    rows = []
    for name, grp in [("All posts", ev), ("Announcement-like posts", ev[ann]), ("Other posts", ev[~ann])]:
        if len(grp) < 5 or len(rnd) < 5:
            continue
        lo, hi = AN._boot_diff(grp, rnd, "large", np.mean)
        rows.append({"group": name, "n": len(grp), "large_rate": grp["large"].mean(),
                     "random_large_rate": rnd["large"].mean(),
                     "ratio": grp["large"].mean() / max(rnd["large"].mean(), 1e-9),
                     "diff_lo": lo, "diff_hi": hi, "mean_abs_z": grp["absz"].mean(),
                     "random_mean_abs_z": rnd["absz"].mean()})
    return pd.DataFrame(rows)
