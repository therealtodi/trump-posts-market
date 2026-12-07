"""Figures for the manuscript and the slides (static PNG, 200 dpi)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from . import config as C

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def event_path(posts, rnd, mkt):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for d, col, lab in [(rnd, GREY, "Random times (placebo)"), (posts, BLUE, "All posts"),
                        (mkt, ORANGE, "Announcement-like posts")]:
        ax.plot(d.k, d["mean"], color=col, label=lab)
        ax.fill_between(d.k, d["mean"] - 1.96 * d.se, d["mean"] + 1.96 * d.se, color=col, alpha=0.12, lw=0)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.axhline(1, color="#cccccc", lw=1)
    ax.set_xlabel("Minutes relative to the first tradable minute after the post")
    ax.set_ylabel("|1-min return| / normal level")
    ax.set_title("S&P 500 ETF: abnormal absolute returns around posts")
    ax.legend(loc="upper left")
    _save(fig, "figure3_event_path.png")


def topic_bars(bt):
    d = bt[bt.n >= 20].sort_values("large_any")       # too few events give unreliable rates
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cols = [GREY if t == "random times" else BLUE for t in d.topic]
    ax.barh(d.topic.str.replace("_", " "), 100 * d.large_any, color=cols, height=0.6)
    for y, (v, n) in enumerate(zip(d.large_any, d.n)):
        ax.text(100 * v + 0.3, y, f"{100*v:.1f}%  (n={n:,})", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(f"Share of events followed by a large move (|z| > {C.LARGE_MOVE_Z}) in any market within {C.MAIN_HORIZON} min, %")
    ax.set_title("Which posts move markets?")
    ax.grid(axis="y", visible=False)
    _save(fig, "figureC1_topics.png")


def decay_by_half_year(dec):
    """Large-move rate after posts, by half-year: are markets learning to ignore the posts?"""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(dec)); w = 0.26
    for k, (col, colr, lab) in enumerate([("large_rate_random", GREY, "Random times"),
                                          ("large_rate_all", BLUE, "All posts"),
                                          ("large_rate_announcements", ORANGE, "Announcement-like posts")]):
        ax.bar(x + (k - 1) * w, 100 * dec[col], width=w - 0.03, color=colr, label=lab)
    for i, n in enumerate(dec.n_announcements):
        ax.text(i + w, 100 * dec.large_rate_announcements.iloc[i] + 0.4, f"n={n}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(dec.period)
    ax.set_ylabel(f"Share of large S&P moves within {C.MAIN_HORIZON} min, %")
    ax.set_title("Do markets still react? Large-move rate by half-year")
    ax.set_ylim(0, 100 * dec[["large_rate_random", "large_rate_all", "large_rate_announcements"]].max().max() * 1.35)
    ax.legend(fontsize=8, ncol=3, loc="upper center"); ax.grid(axis="x", visible=False)
    _save(fig, "figure4_decay.png")


def roc_calibration(pred, target):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    names = {"logit_market": ("Logit, market only", GREY), "logit_text": ("Logit, text only", "#ee7fac"),
             "logit_full": ("Logit, market + text", AQUA),
             "rf_full": ("Random forest", ORANGE), "xgb_full": ("XGBoost", BLUE)}
    from sklearn.metrics import roc_auc_score
    for k, (lab, col) in names.items():
        if f"p_{k}" not in pred:
            continue
        fpr, tpr, _ = roc_curve(pred[target], pred[f"p_{k}"])
        axs[0].plot(fpr, tpr, color=col, label=f"{lab} (AUC {roc_auc_score(pred[target], pred[f'p_{k}']):.2f})")
    axs[0].plot([0, 1], [0, 1], color="#cccccc", lw=1)
    axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate")
    axs[0].set_title("Out-of-sample ROC (walk-forward)"); axs[0].legend(fontsize=8, loc="lower right")
    for k in ["logit_full", "xgb_full"]:
        lab, col = names[k]
        fp, mp = calibration_curve(pred[target], pred[f"p_{k}"], n_bins=8, strategy="quantile")
        axs[1].plot(mp, fp, marker="o", ms=5, color=col, label=lab)
    lim = max(0.05, pred[[c for c in pred if c.startswith("p_")]].quantile(0.99).max())
    axs[1].plot([0, lim], [0, lim], color="#cccccc", lw=1)
    axs[1].set_xlabel("Predicted probability"); axs[1].set_ylabel("Observed frequency")
    axs[1].set_title("Calibration"); axs[1].legend(fontsize=8)
    _save(fig, "figure5_roc_calibration.png")


def importance(imp):
    d = imp.sort_values("auc_drop")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(d.group, d.auc_drop, xerr=d.sd, color=BLUE, height=0.55, error_kw={"ecolor": INK2, "lw": 1})
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Fall in test AUC when the group is shuffled")
    ax.set_title("What the model relies on (group permutation importance)")
    ax.grid(axis="y", visible=False)
    _save(fig, "figure6_importance.png")


def shap_summary(model, X):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    plt.figure(figsize=(7, 4.5))
    shap.summary_plot(sv, X, max_display=12, show=False, plot_size=None)
    plt.title("SHAP values: direction and size of each feature's effect", fontsize=11)
    plt.tight_layout(); plt.savefig(C.FIGURES / "figureC2_shap.png", bbox_inches="tight", dpi=200); plt.close()


def backtest_plot(daily_bh, daily_ai, evp, alert):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for d, col, lab in [(daily_bh, GREY, "Always invested"), (daily_ai, BLUE, "De-risk on AI alerts")]:
        eq = np.exp(d.cumsum())
        axs[0].plot(eq.index, eq.values, color=col, label=lab, lw=1.6)
    axs[0].set_title("Growth of $1 in the S&P 500 ETF (test period, net of costs)")
    axs[0].legend()
    r = evp[f"r_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"] * 1e4
    bins = np.linspace(np.nanquantile(r, 0.005), np.nanquantile(r, 0.995), 50)
    axs[1].hist(r[~alert], bins=bins, color=GREY, alpha=0.6, density=True, label="Not flagged")
    axs[1].hist(r[alert], bins=bins, color=BLUE, alpha=0.6, density=True, label="Flagged by the model")
    axs[1].set_xlabel(f"{C.MAIN_HORIZON}-min return after the post, bps"); axs[1].set_ylabel("Density")
    axs[1].set_title("Flagged windows are riskier"); axs[1].legend(fontsize=8)
    _save(fig, "figure7_backtest.png")


def examples(ev, g, n=3, keywords=None):
    """Price paths around the largest market-topic moves, with the post text (hero figure)."""
    from .events import N_MIN
    z = f"z_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"
    cand = ev[(ev.action_language == 1) | (ev.topic_any_market == 1)].copy()
    if keywords:
        cand = cand[cand.text.str.lower().str.contains("|".join(keywords))]
    cand = cand.reindex(cand[z].abs().sort_values(ascending=False).index).head(n)
    fig, axs = plt.subplots(1, len(cand), figsize=(4.6 * len(cand), 4.2), squeeze=False)
    for ax, (_, e) in zip(axs[0], cand.iterrows()):
        i = g.day_pos[e.day]; m = int(e.m0)
        a, b = max(0, m - 30), min(N_MIN, m + 60)
        path = 1e4 * (g.L[i, a:b + 1] - g.L[i, m])
        ax.plot(np.arange(a, b + 1) - m, path, color=BLUE)
        ax.axvline(0, color=ORANGE, lw=1.2, ls="--")
        import textwrap
        txt = e.text if len(e.text) < 160 else e.text[:157] + "..."
        txt = "\n".join(textwrap.wrap("\u201c" + txt + "\u201d", 55))
        move = 1e4 * e[f"r_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"]
        ax.set_title(f"{e.ts:%d %b %Y, %H:%M} ET  |  30-min move {move:+.0f} bps", fontsize=9.5, loc="left", fontweight="bold")
        ax.text(0.0, -0.27, txt, transform=ax.transAxes, fontsize=8, va="top", color=INK2)
        ax.set_xlabel("Minutes from post"); ax.set_ylabel("SPY, bps vs post time")
    _save(fig, "figure2_largest_reactions.png")


def bloomberg_plot(t):
    """Large-move rate after posts vs random times, Bloomberg futures, by market and time of day."""
    d = t[t.group == "All posts"].copy()
    d["mkt"] = d.market.str.split(" ").str[0]
    mk = list(dict.fromkeys(d.mkt))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, win, ttl in [(axs[0], "outside 9:30-16:00", "Posts outside US trading hours"),
                         (axs[1], "regular hours", "Posts in US trading hours")]:
        s = d[d.window == win].set_index("mkt").reindex(mk)
        x = np.arange(len(mk)); w = 0.38
        ax.bar(x - w / 2, 100 * s.random_large_rate, w - 0.04, color=GREY, label="Random times")
        ax.bar(x + w / 2, 100 * s.large_rate, w - 0.04, color=BLUE, label="After posts")
        ax.set_xticks(x); ax.set_xticklabels(mk); ax.set_title(ttl); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel(f"Large {C.MAIN_HORIZON}-min moves, %"); axs[0].legend(fontsize=8)
    fig.suptitle("Bloomberg futures, June to December 2026: no abnormal reactions, day or night", fontsize=11)
    _save(fig, "figure8_bloomberg.png")


def pipeline_diagram():
    """Where AI enters the workflow (orange = AI / machine-learning components)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

    def box(x, y, w, h, title, body, ai=False):
        col = ORANGE if ai else "#4a5b70"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="#fff4ee" if ai else "#f1f4f8", ec=col, lw=1.6))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=7.6, color=INK, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#7a8899", lw=1.3))

    box(1, 27, 17, 15, "Posts", "7,673 Truth Social posts\n(CNN archive, ms timestamps)\n-> 3,588 events")
    box(1, 4, 17, 15, "Prices", "1-minute bars\nAlpaca ETFs (2025-26)\nBloomberg futures (H2 2026)")
    box(23, 27, 22, 15, "AI reads the text", "MiniLM embeddings -> PCA\nFinBERT tone\nannouncement detector\nK-means themes", ai=True)
    box(23, 4, 22, 15, "Market state", "volatility in the last hour\nVIX, time of day\n(+ event study vs placebo)")
    box(51, 14, 22, 17, "Predict turbulence", "logit benchmarks\nrandom forest, XGBoost\nwalk-forward + embargo\nno look-ahead", ai=True)
    box(79, 14, 20, 17, "Decide & evaluate", "P(large move in 30 min)\n-> halve S&P exposure\nSharpe, drawdown,\nturnover, costs")
    arrow(18.6, 34.5, 22.4, 34.5); arrow(18.6, 11.5, 22.4, 11.5)
    arrow(45.6, 34.5, 50.4, 25); arrow(45.6, 11.5, 50.4, 20); arrow(73.6, 22.5, 78.4, 22.5)
    ax.text(50, 0.6, "Orange: AI and machine-learning components. Every prediction is out of sample.",
            ha="center", fontsize=8, color=INK2)
    _save(fig, "figure1_pipeline.png")
