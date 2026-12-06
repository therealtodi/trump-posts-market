"""Intraday prices from three interchangeable sources.

All loaders return the same thing: a wide DataFrame of 1-minute closing prices, one column per
ticker, indexed by the END of each minute bar in New York time, regular session only (9:30-16:00).
Indexing by the end of the bar means that the price at time t uses only trades up to t (no look-ahead).

  * Alpaca (free account, minute bars since 2016)      -> main source, reproducible
  * Bloomberg Excel export (terminal, licence-restricted) -> robustness, not redistributed
  * Yahoo Finance (hourly bars, no account)             -> fallback
"""
import os
import time

import numpy as np
import pandas as pd
import requests

from . import config as C


def _regular_session(df: pd.DataFrame) -> pd.DataFrame:
    t = df.index.tz_convert(C.TZ)
    df.index = t
    mins = t.hour * 60 + t.minute
    keep = (mins > 9 * 60 + 30) & (mins <= 16 * 60) & (t.dayofweek < 5)
    return df[keep]


# ----------------------------------------------------------------------------- Alpaca
def load_alpaca(symbols=C.ASSETS, start=C.SAMPLE_START, end=C.SAMPLE_END,
                key=None, secret=None, feed="sip", cache=True) -> pd.DataFrame:
    """1-minute bars from the Alpaca Market Data API v2 (free plan: history since 2016)."""
    path = C.DATA_RAW / "prices_alpaca_1min.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    key = key or os.environ["APCA_API_KEY_ID"]
    secret = secret or os.environ["APCA_API_SECRET_KEY"]
    url = "https://data.alpaca.markets/v2/stocks/bars"
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    frames = []
    for sym in symbols:
        params = {"symbols": sym, "timeframe": "1Min", "start": f"{start}T00:00:00Z",
                  "end": f"{end}T00:00:00Z", "limit": 10000, "adjustment": "all", "feed": feed}
        rows = []
        while True:
            r = requests.get(url, headers=headers, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(3)
                continue
            r.raise_for_status()
            js = r.json()
            rows += js.get("bars", {}).get(sym, [])
            tok = js.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
        b = pd.DataFrame(rows)
        s = pd.Series(b["c"].values, index=pd.to_datetime(b["t"], utc=True) + pd.Timedelta(minutes=1), name=sym)
        frames.append(s)
        print(f"  {sym}: {len(s):,} minute bars")
    px = pd.concat(frames, axis=1).sort_index()
    px.to_parquet(C.DATA_RAW / "prices_alpaca_1min_allhours.parquet")   # kept for extended-hours checks
    px = _regular_session(px)
    if cache:
        px.to_parquet(path)
    return px


# ----------------------------------------------------------------------------- Bloomberg
def load_bloomberg_csv(paths: dict) -> pd.DataFrame:
    """Read 1-minute bars exported from the Bloomberg Excel add-in (Intraday Bar, interval 1).

    `paths` maps a column name to a CSV with a timestamp column and a close/last price column.
    Bloomberg stamps a bar with its START time in the terminal's time zone; set BBG_TZ if needed.
    """
    tz = os.environ.get("BBG_TZ", C.TZ)
    out = []
    for name, p in paths.items():
        d = pd.read_csv(p)
        tcol = [c for c in d.columns if c.lower() in ("date", "time", "datetime", "dates", "timestamp")][0]
        ccol = [c for c in d.columns if c.lower() in ("close", "last_price", "px_last", "last")][0]
        idx = pd.to_datetime(d[tcol]).dt.tz_localize(tz) + pd.Timedelta(minutes=1)
        out.append(pd.Series(d[ccol].values, index=idx, name=name))
    return _regular_session(pd.concat(out, axis=1).sort_index())


# ----------------------------------------------------------------------------- Yahoo
def load_yahoo_daily(tickers=("^VIX",), start="2024-11-01", end=C.SAMPLE_END) -> pd.DataFrame:
    import yfinance as yf
    path = C.DATA_RAW / "yahoo_daily.parquet"
    if path.exists():
        return pd.read_parquet(path)
    d = yf.download(list(tickers), start=start, end=end, progress=False, auto_adjust=True)["Close"]
    d.to_parquet(path)
    return d


def load_yahoo_hourly(symbols=C.ASSETS) -> pd.DataFrame:
    """Fallback: 60-minute bars (Yahoo keeps about two years of hourly history)."""
    import yfinance as yf
    path = C.DATA_RAW / "prices_yahoo_1h.parquet"
    if path.exists():
        return pd.read_parquet(path)
    d = yf.download(list(symbols), period="730d", interval="1h", progress=False, auto_adjust=True)["Close"]
    d.index = d.index + pd.Timedelta(hours=1)          # stamp by bar end
    d = d.tz_convert(C.TZ)
    d.to_parquet(path)
    return d


# ----------------------------------------------------------------------------- synthetic (tests only)
def synthetic_minutes(symbols=C.ASSETS, start=C.SAMPLE_START, end=C.SAMPLE_END, seed=0) -> pd.DataFrame:
    """Random-walk minute prices with U-shaped intraday volatility, used only to test the code."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end, inclusive="left")
    minutes = np.arange(1, 391)
    u = 1 + 1.5 * np.exp(-minutes / 30) + 0.8 * np.exp(-(390 - minutes) / 30)
    idx, vals = [], []
    level = np.full(len(symbols), 100.0)
    for d in days:
        sig = 0.0006 * u[:, None] * rng.lognormal(0, 0.3, len(symbols))
        r = rng.standard_t(4, (390, len(symbols))) * sig / np.sqrt(2)
        path = level * np.exp(np.cumsum(r, axis=0))
        level = path[-1]
        idx.append(pd.Timestamp(d, tz=C.TZ) + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(minutes, "min"))
        vals.append(path)
    return pd.DataFrame(np.vstack(vals), index=pd.DatetimeIndex(np.concatenate(idx)), columns=list(symbols))
