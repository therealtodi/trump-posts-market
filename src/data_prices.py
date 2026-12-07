"""Market data loaders.

  * Alpaca (free account, minute bars since 2016) -> 1-minute ETF prices, the main source.
    Returned as a wide DataFrame of closing prices, one column per ticker, indexed by the END of
    each minute bar in New York time, regular session only (9:30-16:00). Indexing by the end of the
    bar means that the price at time t uses only trades up to t (no look-ahead).
  * Yahoo Finance -> previous-day VIX close.
  * Bloomberg futures (robustness, licence-restricted) are read in src/bloomberg.py.

Both downloads are cached in data/raw/, so the paper's inputs are frozen and the run is reproducible.
"""
import os
import time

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


# ----------------------------------------------------------------------------- Yahoo
def load_yahoo_daily(tickers=("^VIX",), start="2024-11-01", end=C.SAMPLE_END) -> pd.DataFrame:
    import yfinance as yf
    path = C.DATA_RAW / "yahoo_daily.parquet"
    if path.exists():
        return pd.read_parquet(path)
    d = yf.download(list(tickers), start=start, end=end, progress=False, auto_adjust=True)["Close"]
    d.to_parquet(path)
    return d
