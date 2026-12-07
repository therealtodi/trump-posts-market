"""Event study: market reaction in the minutes after each post.

For an event at minute t0 (post time + latency) and horizon h the reaction is the log return
r = log P(t0+h) - log P(t0). To decide whether it is unusual we compare it with the variance
that the same clock window (for example 10:41-11:11) had, on average, over the previous 20
trading days. This "normal" variance captures both the intraday U-shape of volatility and the
current volatility regime, and it only uses past data:

    z = r / sqrt( mean over the 20 previous days of the realised variance in [t0, t0+h] )

A large move is |z| > 2. Under normal returns this happens about 4.6% of the time.
"""
import numpy as np
import pandas as pd

from . import config as C

N_MIN = 390          # minutes in the regular session
OPEN_MIN = 9 * 60 + 30
LOOKBACK = 20        # days used for the "normal" variance


class Grid:
    """Prices of one asset as a (days x 391) matrix of log prices at minute ends 0..390."""

    def __init__(self, px: pd.Series, open_min=OPEN_MIN, n_min=N_MIN):
        """open_min: session start in minutes after midnight (New York); n_min: session length.
        Regular session 9:30-16:00 by default; 4:00-20:00 (240, 960) for extended hours."""
        self.open_min, self.n = open_min, n_min
        px = px.dropna()
        t = px.index
        day = t.normalize().tz_localize(None)
        minute = (t.hour * 60 + t.minute) - open_min
        df = pd.DataFrame({"day": day, "m": minute, "lp": np.log(px.values)})
        df = df[(df.m >= 0) & (df.m <= n_min)]
        mat = df.pivot_table(index="day", columns="m", values="lp", aggfunc="last")
        mat = mat.reindex(columns=range(0, n_min + 1))
        mat = mat.ffill(axis=1)
        mat[0] = mat[0].fillna(mat[1])                       # opening level when missing
        self.days = mat.index
        self.L = mat.values                                   # log prices
        ret = np.diff(self.L, axis=1)                         # 1-min returns, columns 1..390
        ret = np.nan_to_num(ret)
        self.R2cum = np.concatenate([np.zeros((len(ret), 1)), np.cumsum(ret ** 2, axis=1)], axis=1)
        self.absret = np.concatenate([np.zeros((len(ret), 1)), np.abs(ret)], axis=1)
        # cumulative over days, to average the previous LOOKBACK days in O(1)
        self.R2cc = np.vstack([np.zeros((1, n_min + 1)), np.cumsum(self.R2cum, axis=0)])
        self.ABScc = np.vstack([np.zeros((1, n_min + 1)), np.cumsum(self.absret, axis=0)])
        self.day_pos = {d: i for i, d in enumerate(self.days)}

    def normal_var(self, i, a, b):
        """Average realised variance in minutes (a, b] over the LOOKBACK days before day i."""
        if i < LOOKBACK:
            return np.nan
        tot = (self.R2cc[i, b] - self.R2cc[i - LOOKBACK, b]) - (self.R2cc[i, a] - self.R2cc[i - LOOKBACK, a])
        return tot / LOOKBACK

    def normal_abs(self, i, m):
        if i < LOOKBACK:
            return np.nan
        return (self.ABScc[i, m] - self.ABScc[i - LOOKBACK, m]) / LOOKBACK


def to_minute(ts: pd.Series, latency=C.LATENCY_MIN, open_min=OPEN_MIN):
    """Session day and first full minute at which a trader could act on the post."""
    t = ts + pd.Timedelta(minutes=latency)
    t = t.dt.tz_convert("UTC").dt.ceil("min").dt.tz_convert(C.TZ)   # round in UTC: no DST ambiguity
    day = t.dt.normalize().dt.tz_localize(None)
    m = (t.dt.hour * 60 + t.dt.minute) - open_min
    return day, m


def reactions(times: pd.DataFrame, grids: dict, horizons=C.HORIZONS, latency=C.LATENCY_MIN) -> pd.DataFrame:
    """Returns, z-scores and pre-event market state for each row of `times` (columns: ts)."""
    g0 = next(iter(grids.values()))
    day, m0 = to_minute(times["ts"], latency=latency, open_min=g0.open_min)
    out = times.copy()
    out["day"], out["m0"] = day.values, m0.values
    maxh = max(horizons)
    in_session = (out.m0 >= 1) & (out.m0 + maxh <= g0.n) & (out.ts.dt.dayofweek < 5)
    out = out[in_session].copy()
    for name, g in grids.items():
        pos = out["day"].map(g.day_pos)
        for h in horizons:
            r, z = [], []
            for i, m in zip(pos, out.m0):
                if pd.isna(i):
                    r.append(np.nan); z.append(np.nan); continue
                i = int(i)
                rr = g.L[i, m + h] - g.L[i, m]
                nv = g.normal_var(i, m, m + h)
                r.append(rr)
                z.append(rr / np.sqrt(nv) if nv and nv > 0 else np.nan)
            out[f"r_{name}_{h}"] = r
            out[f"z_{name}_{h}"] = z
        # market state just before the event (information available at t0)
        pre_v, pre_r = [], []
        for i, m in zip(pos, out.m0):
            if pd.isna(i):
                pre_v.append(np.nan); pre_r.append(np.nan); continue
            i = int(i); a = max(0, m - 60)
            rv = g.R2cum[i, m] - g.R2cum[i, a]
            nv = g.normal_var(i, a, m)
            pre_v.append(np.log(rv / nv) if nv and nv > 0 and rv > 0 else np.nan)
            pre_r.append((g.L[i, m] - g.L[i, a]) / np.sqrt(nv) if nv and nv > 0 else np.nan)
        out[f"pre_logvol_{name}"] = pre_v
        out[f"pre_ret_{name}"] = pre_r
    return out


def add_targets(ev: pd.DataFrame, h=C.MAIN_HORIZON, z=C.LARGE_MOVE_Z, assets=C.ASSETS) -> pd.DataFrame:
    for a in assets:
        if f"z_{a}_{h}" in ev:
            ev[f"large_{a}"] = (ev[f"z_{a}_{h}"].abs() > z).astype(int)
    cols = [f"z_{a}_{h}" for a in assets if f"z_{a}_{h}" in ev]
    ev["large_any"] = (ev[cols].abs() > z).any(axis=1).astype(int)
    ev["up_" + C.PRIMARY_ASSET] = (ev[f"r_{C.PRIMARY_ASSET}_{h}"] > 0).astype(int)
    return ev


def random_times(events: pd.DataFrame, grid: Grid, n=None, exclude=(-30, 60), seed=C.RANDOM_STATE):
    """Placebo timestamps: random session minutes that are not close to any post."""
    rng = np.random.default_rng(seed)
    n = n or len(events)
    busy = {}
    d, m = to_minute(events["ts"], latency=0, open_min=grid.open_min)
    for dd, mm in zip(d, m):
        busy.setdefault(dd, []).append(mm)
    days = [x for x in grid.days[LOOKBACK:]]
    out = []
    while len(out) < n:
        dd = days[rng.integers(len(days))]
        mm = int(rng.integers(1, grid.n - max(C.HORIZONS)))
        if any(exclude[0] <= mm - b <= exclude[1] for b in busy.get(dd, [])):
            continue
        out.append(pd.Timestamp(dd, tz=C.TZ) + pd.Timedelta(minutes=grid.open_min + mm - C.LATENCY_MIN))
    return pd.DataFrame({"ts": pd.to_datetime(out).tz_convert(C.TZ) if pd.to_datetime(out).tz else pd.to_datetime(out)})


def abnormal_abs_path(times: pd.DataFrame, g: Grid, before=30, after=60) -> pd.DataFrame:
    """Average |1-min return| relative to its normal level, minute by minute around t0."""
    day, m0 = to_minute(times["ts"], open_min=g.open_min)
    ks = np.arange(-before, after + 1)
    rows = []
    for dd, m in zip(day, m0):
        i = g.day_pos.get(dd)
        if i is None or i < LOOKBACK or m - before < 1 or m + after > g.n:
            continue
        vals = []
        for k in ks:
            nrm = g.normal_abs(i, m + k)
            vals.append(g.absret[i, m + k] / nrm if nrm and nrm > 0 else np.nan)
        rows.append(vals)
    arr = np.array(rows, dtype=float)
    return pd.DataFrame({"k": ks, "mean": np.nanmean(arr, 0),
                         "se": np.nanstd(arr, 0) / np.sqrt(np.sum(~np.isnan(arr), 0))})
