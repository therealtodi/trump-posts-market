"""Economic value of the alerts.

Strategy (as in the regime rule of Lecture 5): an investor holds the S&P 500 ETF. When the model
flags a post as high risk, exposure is cut from 100% to 50% for the next 30 minutes, then
restored. Alerts use only out-of-sample predictions and a threshold fixed on training data.

Benchmarks: always invested; de-risk after every post; de-risk after random posts at the same
frequency as the model (1,000 draws); de-risk on the market-state-only model.
Costs: COST_BPS basis points per unit of exposure traded.
"""
import numpy as np
import pandas as pd

from . import config as C
from .events import N_MIN, Grid


def minute_returns(g: Grid, days):
    """Matrix of 1-min returns for the chosen days plus the overnight gap (held at full exposure)."""
    pos = [g.day_pos[d] for d in days if d in g.day_pos]
    L = g.L[pos]
    intraday = np.diff(L, axis=1)
    prev_close = np.r_[np.nan, g.L[:, -1]][pos]
    gap = np.nan_to_num(L[:, 0] - prev_close)
    return np.nan_to_num(intraday), gap, [g.days[i] for i in pos]


def run(g: Grid, days, alerts: pd.DataFrame, horizon=C.MAIN_HORIZON, exposure=C.DERISK_EXPOSURE, cost_bps=C.COST_BPS):
    """alerts: DataFrame with columns day, m0 of the events that trigger de-risking."""
    R, gap, dlist = minute_returns(g, days)
    E = np.ones_like(R)
    dpos = {d: i for i, d in enumerate(dlist)}
    for d, m in zip(alerts["day"], alerts["m0"]):
        i = dpos.get(d)
        if i is None:
            continue
        E[i, m:min(m + horizon, g.n)] = exposure       # E[:, j] applies to the return of minute j+1
    dE = np.abs(np.diff(np.concatenate([np.ones((len(E), 1)), E, np.ones((len(E), 1))], axis=1), axis=1)).sum(1)
    daily = gap + (E * R).sum(1) - dE * cost_bps / 1e4
    return pd.Series(daily, index=pd.DatetimeIndex(dlist)), dE.sum()


def stats(daily: pd.Series, turnover: float):
    ann = 252
    eq = daily.cumsum().apply(np.exp)
    dd = eq / eq.cummax() - 1
    years = len(daily) / ann
    return {"ann_return_%": 100 * daily.mean() * ann, "ann_vol_%": 100 * daily.std() * np.sqrt(ann),
            "sharpe": daily.mean() / daily.std() * np.sqrt(ann), "max_drawdown_%": 100 * dd.min(),
            "turnover_per_year": turnover / years}


def event_window_risk(ev, mask, asset=C.PRIMARY_ASSET, h=C.MAIN_HORIZON):
    """Risk inside the 30-minute windows that were flagged vs not flagged."""
    z = ev[f"z_{asset}_{h}"]
    r = ev[f"r_{asset}_{h}"] * 1e4
    return pd.DataFrame({
        "flagged": [mask.sum(), r[mask].mean(), r[mask].abs().mean(), r[mask].std(), (z[mask].abs() > C.LARGE_MOVE_Z).mean()],
        "not_flagged": [(~mask).sum(), r[~mask].mean(), r[~mask].abs().mean(), r[~mask].std(), (z[~mask].abs() > C.LARGE_MOVE_Z).mean()],
    }, index=["events", "mean_ret_bps", "mean_|ret|_bps", "sd_ret_bps", "share_large_moves"])


def directional(ev, mask, signal, asset=C.PRIMARY_ASSET, h=C.MAIN_HORIZON, cost_bps=C.COST_BPS):
    """Secondary test: trade in the direction of `signal` on flagged events, round-trip costs."""
    r = ev.loc[mask, f"r_{asset}_{h}"] * 1e4
    s = np.sign(signal[mask])
    pnl = s * r - 2 * cost_bps
    pnl = pnl[s != 0]
    return {"trades": len(pnl), "hit_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
            "mean_bps": float(pnl.mean()) if len(pnl) else np.nan,
            "t_stat": float(pnl.mean() / pnl.std() * np.sqrt(len(pnl))) if len(pnl) > 2 else np.nan}
