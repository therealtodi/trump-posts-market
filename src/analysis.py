"""Statistical tests for the event study, an extended-hours check and the decay over time."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from . import config as C
from . import events as E


def announcement_mask(ev):
    """Announcement-like post: action language, or top decile of similarity to announcement prototypes."""
    return (ev["action_language"] == 1) | (ev["announce_sim"] >= ev["announce_sim"].quantile(0.9))


def _boot_diff(a: pd.DataFrame, b: pd.DataFrame, col, fn, n_boot=2000, seed=C.RANDOM_STATE):
    """Difference fn(a) - fn(b) with a 95% interval, resampling whole days in each group."""
    rng = np.random.default_rng(seed)
    ga = [g[col].values for _, g in a.groupby("day")]
    gb = [g[col].values for _, g in b.groupby("day")]
    diffs = []
    for _ in range(n_boot):
        xa = np.concatenate([ga[i] for i in rng.integers(len(ga), size=len(ga))])
        xb = np.concatenate([gb[i] for i in rng.integers(len(gb), size=len(gb))])
        diffs.append(fn(xa) - fn(xb))
    return np.quantile(diffs, [0.025, 0.975])


def event_tests(ev, rnd, asset=C.PRIMARY_ASSET, h=C.MAIN_HORIZON, label=""):
    """Large-move rate and mean |z| for groups of posts against random times (placebo)."""
    z = f"z_{asset}_{h}"
    ev, rnd = ev.dropna(subset=[z]).copy(), rnd.dropna(subset=[z]).copy()
    for d in (ev, rnd):
        d["absz"] = d[z].abs()
        d["large"] = (d["absz"] > C.LARGE_MOVE_Z).astype(float)
    ann = announcement_mask(ev)
    rows = []
    for name, g in [("All posts", ev), ("Announcement-like posts", ev[ann]), ("Other posts", ev[~ann])]:
        lo, hi = _boot_diff(g, rnd, "large", np.mean)
        lo2, hi2 = _boot_diff(g, rnd, "absz", np.mean)
        rows.append({"sample": label, "group": name, "n": len(g),
                     "large_rate": g["large"].mean(), "random_large_rate": rnd["large"].mean(),
                     "ratio": g["large"].mean() / rnd["large"].mean(),
                     "diff_lo": lo, "diff_hi": hi,
                     "mean_abs_z": g["absz"].mean(), "random_mean_abs_z": rnd["absz"].mean(),
                     "absz_diff_lo": lo2, "absz_diff_hi": hi2,
                     "mannwhitney_p": mannwhitneyu(g["absz"], rnd["absz"], alternative="greater").pvalue})
    return pd.DataFrame(rows)


def extended_hours(ev_text: pd.DataFrame, px_all: pd.DataFrame, asset=C.PRIMARY_ASSET):
    """Same event study on SPY from 4:00 to 20:00 New York time (pre- and post-market trading).

    Many posts arrive in the evening or early morning, outside the regular session. Extended-hours
    trading is thinner, but the normalisation by the same clock window over the previous 20 days
    accounts for the lower liquidity of those minutes.
    """
    s = px_all[asset].dropna()
    s.index = s.index.tz_convert(C.TZ)
    g = E.Grid(s, open_min=4 * 60, n_min=16 * 60)
    base = ev_text[["ts", "action_language", "announce_sim"]].copy()
    r = E.reactions(base, {asset: g})
    r = r.dropna(subset=[f"z_{asset}_{C.MAIN_HORIZON}"])
    rnd = E.random_times(r, g)
    rnd = E.reactions(rnd, {asset: g})
    mins = r["ts"].dt.hour * 60 + r["ts"].dt.minute
    r["regular_hours"] = (mins >= 9 * 60 + 30) & (mins < 16 * 60)
    out = event_tests(r, rnd, asset=asset, label="SPY 4:00-20:00")
    out_out = event_tests(r[~r.regular_hours], rnd, asset=asset, label="SPY outside 9:30-16:00 only")
    return pd.concat([out, out_out]), r


def decay(ev, rnd, asset=C.PRIMARY_ASSET, h=C.MAIN_HORIZON):
    """Effect of announcement-like posts by half-year: do markets learn to ignore the posts?"""
    z = f"z_{asset}_{h}"
    ann = announcement_mask(ev)
    rows = []
    for (y, half), g in ev.groupby([ev.day.dt.year, (ev.day.dt.month > 6).astype(int)]):
        a = g[ann.loc[g.index]]
        rr = rnd[(rnd.day.dt.year == y) & ((rnd.day.dt.month > 6).astype(int) == half)]
        rows.append({"period": f"{y} H{half + 1}", "n_posts": len(g), "n_announcements": len(a),
                     "large_rate_all": (g[z].abs() > C.LARGE_MOVE_Z).mean(),
                     "large_rate_announcements": (a[z].abs() > C.LARGE_MOVE_Z).mean(),
                     "mean_abs_z_announcements": a[z].abs().mean(),
                     "large_rate_random": (rr[z].abs() > C.LARGE_MOVE_Z).mean()})
    return pd.DataFrame(rows)
