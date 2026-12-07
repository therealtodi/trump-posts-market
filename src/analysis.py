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


def value_of_speed(ev, rnd, grids, latencies=(0, 1, 2, 5), assets=("SPY", "TLT"), h=C.MAIN_HORIZON):
    """How much abnormal movement is left for an investor who acts d minutes after the post.

    For each latency d the 30-minute reaction starts at the first full minute d minutes after the
    post. Excess = mean |z| after announcement-like posts minus mean |z| at random times.
    """
    ann = announcement_mask(ev)
    rows = []
    for d in latencies:
        r = E.reactions(ev[["ts"]].assign(ann=ann.values), {a: grids[a] for a in assets}, horizons=[h, 60], latency=d)
        p = E.reactions(rnd[["ts"]], {a: grids[a] for a in assets}, horizons=[h, 60], latency=d)
        for a in assets:
            z, zr = r[f"z_{a}_{h}"].abs(), p[f"z_{a}_{h}"].abs()
            rows.append({"asset": a, "latency_min": d, "mean_abs_z_announcements": z[r.ann].mean(),
                         "mean_abs_z_random": zr.mean(), "excess": z[r.ann].mean() - zr.mean()})
    out = pd.DataFrame(rows)
    out["excess_vs_latency0"] = out.groupby("asset")["excess"].transform(lambda s: s / s.iloc[0])
    return out


def early_access_split(ev, rnd, grids, cut="2026-08-01", assets=("SPY", "TLT")):
    """Abnormal |return| in the minute of the post and over the next 30 minutes, before and after
    paid early access to the posts became available (1 August 2026)."""
    ann = announcement_mask(ev)
    c = pd.Timestamp(cut, tz=C.TZ)
    rows = []
    for a in assets:
        for period, m, mr in [("before 1 Aug 2026", ev.ts < c, rnd.ts < c), ("from 1 Aug 2026", ev.ts >= c, rnd.ts >= c)]:
            for grp, gm in [("Announcement-like posts", ann & m), ("Other posts", (~ann) & m)]:
                p = E.abnormal_abs_path(ev[gm], grids[a]).set_index("k")["mean"]
                rows.append({"asset": a, "period": period, "group": grp, "n": int(gm.sum()),
                             "minute_of_post": p.loc[-1], "next_minute": p.loc[0], "mean_next_30_min": p.loc[1:30].mean()})
            pr = E.abnormal_abs_path(rnd[mr], grids[a]).set_index("k")["mean"]
            rows.append({"asset": a, "period": period, "group": "Random times", "n": int(mr.sum()),
                         "minute_of_post": pr.loc[-1], "next_minute": pr.loc[0], "mean_next_30_min": pr.loc[1:30].mean()})
    return pd.DataFrame(rows)
