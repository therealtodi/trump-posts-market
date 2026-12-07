"""End-to-end pipeline: python -m src.pipeline

Steps
 1. posts      download, clean, group bursts into events
 2. prices     1-minute bars, regular session
 3. events     returns and z-scores after each event; placebo random times
 4. text       style, topics, FinBERT tone, MiniLM embeddings; K-means themes
 5. models     walk-forward predictions, scores, bootstrap test, interpretation
 6. backtest   de-risking rule vs benchmarks, event-window risk, directional test
 7. outputs    tables/*.csv, figures/*.png, results.json (every number quoted in the paper)
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from . import analysis as AN
from . import backtest as B
from . import bloomberg as BB
from . import config as C
from . import data_posts as P
from . import data_prices as D
from . import events as E
from . import models as M
from . import plots as F
from . import text_features as T

TARGET = f"large_{C.PRIMARY_ASSET}"


def build_events():
    print("1. posts")
    posts = P.prepare_posts(P.download_posts())
    ev = P.group_bursts(posts)
    print(f"   {len(posts):,} posts with text -> {len(ev):,} events (bursts of {C.BURST_MINUTES} min)")

    print("2. prices")
    px = D.load_alpaca()
    grids = {a: E.Grid(px[a]) for a in px.columns if a in C.ASSETS}

    print("3. event study")
    ev["events_prev_24h"] = [((ev.ts < t) & (ev.ts >= t - pd.Timedelta(hours=24))).sum() for t in ev.ts]
    allev = E.reactions(ev, grids)
    allev = E.add_targets(allev)
    vix = D.load_yahoo_daily()["^VIX"]
    vix.index = pd.to_datetime(vix.index).tz_localize(None)
    allev["vix_prev"] = allev["day"].map(lambda d: vix[vix.index < d].iloc[-1] if (vix.index < d).any() else np.nan)
    allev["minute_of_day"] = allev["m0"]
    allev["dow"] = allev["ts"].dt.dayofweek
    allev = allev.dropna(subset=[f"z_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"]).reset_index(drop=True)

    rnd = E.random_times(allev, grids[C.PRIMARY_ASSET])
    rnd = E.add_targets(E.reactions(rnd, grids)).dropna(subset=[f"z_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"])
    print(f"   {len(allev):,} events in regular hours; {len(rnd):,} placebo times")
    return allev, rnd, grids


def add_text(ev):
    print("4. text features")
    ev = pd.concat([ev, T.style_features(ev.text), T.topic_flags(ev.text), T.finbert_tone(ev.text)], axis=1)
    emb = T.embeddings(ev.text)
    ev = pd.concat([ev, T.action_features(ev.text, emb)], axis=1)
    return ev, emb


def themes(ev, emb, ks=range(6, 13)):
    """K-means on embeddings: k chosen by silhouette, clusters named by TF-IDF words."""
    sil = {k: silhouette_score(emb, KMeans(k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(emb),
                               sample_size=min(3000, len(emb)), random_state=C.RANDOM_STATE) for k in ks}
    k = max(sil, key=sil.get)
    lab = KMeans(k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(emb)
    tf = TfidfVectorizer(stop_words="english", max_features=5000, min_df=5)
    X = tf.fit_transform(ev.text)
    words = np.array(tf.get_feature_names_out())
    rows = []
    for c in range(k):
        mask = lab == c
        top = words[np.asarray(X[mask].mean(0)).ravel().argsort()[::-1][:6]]
        rows.append({"cluster": c, "n": int(mask.sum()), "top_words": ", ".join(top),
                     "large_move_rate_SPY": ev.loc[mask, TARGET].mean(),
                     "large_move_rate_any": ev.loc[mask, "large_any"].mean()})
    return lab, pd.DataFrame(rows).sort_values("large_move_rate_any", ascending=False), sil


def main():
    res = {"source": "alpaca"}
    ev, rnd, grids = build_events()
    ev, emb = add_text(ev)
    ev.drop(columns=["text"]).to_parquet(C.DATA_PROC / "events.parquet")
    ev[["ts", "text", "url"]].to_parquet(C.DATA_PROC / "event_texts.parquet")
    rnd.to_parquet(C.DATA_PROC / "placebo.parquet")

    # --- event study ---------------------------------------------------------------------
    es = []
    for a in grids:
        for hh in C.HORIZONS:
            zc = f"z_{a}_{hh}"
            es.append({"asset": a, "h": hh, "posts_large_rate": (ev[zc].abs() > C.LARGE_MOVE_Z).mean(),
                       "random_large_rate": (rnd[zc].abs() > C.LARGE_MOVE_Z).mean(),
                       "posts_mean_abs_z": ev[zc].abs().mean(), "random_mean_abs_z": rnd[zc].abs().mean()})
    es = pd.DataFrame(es); es.to_csv(C.TABLES / "event_study.csv", index=False)
    topic_cols = [c for c in ev.columns if c.startswith("topic_")]
    bytopic = pd.DataFrame([{"topic": c.replace("topic_", ""), "n": int(ev[c].sum()),
                             "large_SPY": ev.loc[ev[c] == 1, TARGET].mean(),
                             "large_any": ev.loc[ev[c] == 1, "large_any"].mean()} for c in topic_cols])
    for name, msk in [("announcement (action language)", ev.action_language == 1),
                      ("top-10% announcement similarity", ev.announce_sim >= ev.announce_sim.quantile(0.9))]:
        bytopic.loc[len(bytopic)] = {"topic": name, "n": int(msk.sum()), "large_SPY": ev.loc[msk, TARGET].mean(),
                                     "large_any": ev.loc[msk, "large_any"].mean()}
    bytopic.loc[len(bytopic)] = {"topic": "random times", "n": len(rnd), "large_SPY": rnd[TARGET].mean(), "large_any": rnd["large_any"].mean()}
    bytopic.to_csv(C.TABLES / "large_moves_by_topic.csv", index=False)
    path_posts = E.abnormal_abs_path(ev, grids[C.PRIMARY_ASSET])
    path_rnd = E.abnormal_abs_path(rnd, grids[C.PRIMARY_ASSET])
    mkt = ev[(ev.action_language == 1) | (ev.announce_sim >= ev.announce_sim.quantile(0.9))]
    path_mkt = E.abnormal_abs_path(mkt, grids[C.PRIMARY_ASSET])
    F.event_path(path_posts, path_rnd, path_mkt)
    pd.DataFrame({"minute": path_posts.k, "all_posts": path_posts["mean"], "announcements": path_mkt["mean"],
                  "random": path_rnd["mean"]}).to_csv(C.TABLES / "event_path.csv", index=False)
    tests = pd.concat([AN.event_tests(ev, rnd, asset=a, label=f"{a} regular hours") for a in grids])
    tests.to_csv(C.TABLES / "event_tests.csv", index=False)
    res["event_tests"] = tests.round(4).to_dict("records")
    vs = AN.value_of_speed(ev, rnd, grids); vs.to_csv(C.TABLES / "value_of_speed.csv", index=False)
    res["value_of_speed"] = vs.round(4).to_dict("records")
    ea = AN.early_access_split(ev, rnd, grids); ea.to_csv(C.TABLES / "early_access_split.csv", index=False)
    res["early_access_split"] = ea.round(4).to_dict("records")
    dec = AN.decay(ev, rnd); dec.to_csv(C.TABLES / "decay.csv", index=False)
    F.decay_by_half_year(dec)
    res["decay"] = dec.round(4).to_dict("records")
    allh = C.DATA_RAW / "prices_alpaca_1min_allhours.parquet"
    if allh.exists():
        print("   extended hours check")
        evall = P.group_bursts(P.prepare_posts(P.download_posts()))
        eall = T.embeddings(evall.text)
        evall = pd.concat([evall, T.action_features(evall.text, eall)], axis=1)
        ext, _ = AN.extended_hours(evall, pd.read_parquet(allh))
        ext.to_csv(C.TABLES / "event_tests_extended_hours.csv", index=False)
        res["extended_hours"] = ext.round(4).to_dict("records")
        if BB.PATH.exists():
            print("   Bloomberg futures check (June-December 2026, around the clock)")
            bt_, chk, cov, _ = BB.run(evall, ev)
            bt_.to_csv(C.TABLES / "bloomberg_futures_tests.csv", index=False)
            F.bloomberg_plot(bt_)
            res["bloomberg"] = {"validation": chk, "coverage": cov}
            (C.TABLES / "bloomberg_summary.json").write_text(json.dumps(res["bloomberg"], indent=2, default=str))
        else:
            print("   Bloomberg file not found (licensed data, not redistributed): using the saved results")
            res["bloomberg"] = json.loads((C.TABLES / "bloomberg_summary.json").read_text())
    F.topic_bars(bytopic)
    res["n_events"] = len(ev); res["n_placebo"] = len(rnd)
    res["event_study"] = es.to_dict("records")

    # --- themes ----------------------------------------------------------------------------
    print("   K-means themes")
    lab, th, sil = themes(ev, emb)
    ev["theme"] = lab
    th.to_csv(C.TABLES / "themes_kmeans.csv", index=False)
    res["kmeans_k"] = int(th.shape[0]); res["silhouette"] = {int(k): float(v) for k, v in sil.items()}

    # --- models ------------------------------------------------------------------------------
    print("5. walk-forward models")
    pred = M.walk_forward(ev, emb, TARGET)
    pred.to_parquet(C.DATA_PROC / "oos_predictions.parquet")
    sc = M.score_table(pred, TARGET); sc.to_csv(C.TABLES / "model_scores.csv", index=False)
    print(sc.round(3).to_string(index=False))
    res["scores"] = sc.to_dict("records")
    res["boot_xgb_vs_logit_market"] = M.block_bootstrap_auc_diff(pred, TARGET, "xgb_full", "logit_market")
    res["boot_xgb_vs_logit_full"] = M.block_bootstrap_auc_diff(pred, TARGET, "xgb_full", "logit_full")
    res["boot_logit_full_vs_market"] = M.block_bootstrap_auc_diff(pred, TARGET, "logit_full", "logit_market")
    res["boot_logit_announce_vs_market"] = M.block_bootstrap_auc_diff(pred, TARGET, "logit_announce", "logit_market")
    res["boot_rf_vs_logit_market"] = M.block_bootstrap_auc_diff(pred, TARGET, "rf_full", "logit_market")
    # robustness: by year, other targets
    rob = []
    for y in sorted(pred.day.dt.year.unique()):
        s = M.score_table(pred[pred.day.dt.year == y], TARGET); s["subset"] = f"year {y}"; rob.append(s)
    ev["large_surprise"] = ((ev[f"z_{C.PRIMARY_ASSET}_{C.MAIN_HORIZON}"].abs()
                             / np.sqrt(np.exp(ev[f"pre_logvol_{C.PRIMARY_ASSET}"]))) > C.LARGE_MOVE_Z).astype(int)
    for tgt in ["large_surprise", "large_any"] + [f"large_{a}" for a in C.ASSETS if a != C.PRIMARY_ASSET and f"large_{a}" in ev]:
        if ev[tgt].sum() > 30:
            pt = M.walk_forward(ev, emb, tgt, models=["logit_market", "logit_text", "xgb_full"])
            s = M.score_table(pt, tgt); s["subset"] = f"target {tgt}"; rob.append(s)
    pm = M.walk_forward(ev, emb, TARGET, models=["mlp_full"])
    s = M.score_table(pm, TARGET); s["subset"] = "neural network (MLP)"; rob.append(s)
    res["mlp"] = s.round(4).to_dict("records")
    print("   tuned models (hyperparameters chosen on a validation fold inside each training set)")
    tp, chosen = M.tuned_walk_forward(ev, emb, TARGET)
    chosen.to_csv(C.TABLES / "tuning_choices.csv", index=False)
    s = M.score_table(tp, TARGET); s["subset"] = "tuned hyperparameters"; rob.append(s)
    rob = pd.concat(rob); rob.to_csv(C.TABLES / "robustness.csv", index=False)
    res["tuned"] = s.round(4).to_dict("records")
    F.roc_calibration(pred, TARGET)

    print("   interpretation")
    split = f"{pred.day.dt.year.max()}-01-01"
    m, Xte, yte, p, auc, imp = M.interpret(ev, emb, TARGET, split)
    imp.to_csv(C.TABLES / "group_importance.csv", index=False)
    F.importance(imp)
    F.shap_summary(m, Xte)
    res["interpret_auc_test"] = auc

    # --- backtest -----------------------------------------------------------------------------
    print("6. backtest")
    g = grids[C.PRIMARY_ASSET]
    days = sorted(pred.day.unique())
    evp = ev.merge(pred[["ts", "p_xgb_full", "thr_xgb_full", "p_logit_market", "thr_logit_market"]], on="ts")
    alert = evp.p_xgb_full > evp.thr_xgb_full
    alert_mkt = evp.p_logit_market > evp.thr_logit_market
    rows = {}
    ann_rule = evp.action_language == 1
    for name, a in [("Always invested", evp.iloc[0:0]), ("De-risk every post", evp),
                    ("De-risk announcements (simple rule)", evp[ann_rule]),
                    ("De-risk market-only model", evp[alert_mkt]), ("De-risk AI model", evp[alert])]:
        d, to = B.run(g, days, a); rows[name] = B.stats(d, to); rows[name]["n_alerts"] = len(a)
        if name == "De-risk AI model": daily_ai = d
        if name == "Always invested": daily_bh = d
    rng = np.random.default_rng(C.RANDOM_STATE)
    rand_sh = []
    for _ in range(200):
        a = evp.sample(n=int(alert.sum()), random_state=int(rng.integers(1e9)))
        d, to = B.run(g, days, a); rand_sh.append(B.stats(d, to)["sharpe"])
    bt = pd.DataFrame(rows).T
    bt.loc["De-risk random posts (mean of 200)"] = {"sharpe": np.mean(rand_sh)}
    bt.to_csv(C.TABLES / "backtest.csv")
    res["backtest"] = bt.round(4).to_dict("index")
    res["random_sharpe_pct_below_ai"] = float(np.mean(np.array(rand_sh) < rows["De-risk AI model"]["sharpe"]))
    risk = B.event_window_risk(evp, alert); risk.to_csv(C.TABLES / "event_window_risk.csv")
    risk_ann = B.event_window_risk(evp, ann_rule); risk_ann.to_csv(C.TABLES / "event_window_risk_announcements.csv")
    res["event_window_risk_announcements"] = risk_ann.to_dict()
    res["event_window_risk"] = risk.to_dict()
    res["directional_tone"] = B.directional(evp, alert, evp["tone"])
    res["directional_tone_announcements"] = B.directional(evp, ann_rule, evp["tone"])
    F.backtest_plot(daily_bh, daily_ai, evp, alert)

    F.examples(ev, grids[C.PRIMARY_ASSET])
    F.pipeline_diagram()
    with open(C.ROOT / "results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    manuscript_tables()
    print("done: tables/, figures/ and results.json written")
    return res


def manuscript_tables():
    """Tables 1 to 3 of the manuscript, in the paper's layout, built from the full result tables."""
    T = C.TABLES
    pct = lambda x: f"{100 * x:.1f}%"
    # Table 1: large-move rate after posts and at random times, regular hours
    et = pd.read_csv(T / "event_tests.csv")
    spy, tlt = (et[et["sample"] == f"{a} regular hours"].set_index("group") for a in ("SPY", "TLT"))
    rows = [{"Group": g, "n": int(spy.loc[g, "n"]), "SPY": pct(spy.loc[g, "large_rate"]), "TLT": pct(tlt.loc[g, "large_rate"]),
             "95% CI of difference vs placebo, TLT (pp)": f"{100 * tlt.loc[g, 'diff_lo']:.1f} to {100 * tlt.loc[g, 'diff_hi']:.1f}"}
            for g in ("All posts", "Announcement-like posts", "Other posts")]
    rows.append({"Group": "Random times (placebo)", "n": int(spy.loc["All posts", "n"]),
                 "SPY": pct(spy.loc["All posts", "random_large_rate"]), "TLT": pct(tlt.loc["All posts", "random_large_rate"]),
                 "95% CI of difference vs placebo, TLT (pp)": ""})
    pd.DataFrame(rows).to_csv(T / "table1_large_moves.csv", index=False)
    # Table 2: out-of-sample performance
    names = {"logit_market": "Logit, market", "logit_text": "Logit, text", "logit_announce": "Logit, announce",
             "logit_full": "Logit, full", "rf_full": "Random forest", "xgb_full": "XGBoost"}
    ms = pd.read_csv(T / "model_scores.csv").set_index("model").loc[list(names)]
    t2 = pd.DataFrame({"Model": [names[m] for m in ms.index], "AUC": ms["AUC"].round(3).values,
                       "PR-AUC": ms["PR_AUC"].round(3).values, "Brier": ms["Brier"].round(3).values})
    t2.to_csv(T / "table2_model_performance.csv", index=False)
    # Table 3: SPY managed with alerts, net of costs
    bt = pd.read_csv(T / "backtest.csv", index_col=0)
    labels = {"Always invested": "Always invested", "De-risk every post": "De-risk every post",
              "De-risk announcements (simple rule)": "De-risk on action language",
              "De-risk market-only model": "De-risk, market-only model", "De-risk AI model": "De-risk, AI model (XGBoost)",
              "De-risk random posts (mean of 200)": "De-risk, random posts (200 draws)"}
    rows = []
    for k, lab in labels.items():
        r = bt.loc[k]
        random = k.startswith("De-risk random")
        rows.append({"Strategy": lab,
                     "Return p.a.": "" if random else f"{r['ann_return_%']:.1f}%",
                     "Vol p.a.": "" if random else f"{r['ann_vol_%']:.1f}%",
                     "Sharpe": f"{r['sharpe']:.2f}" + (" (mean)" if random else ""),
                     "Max DD": "" if random else f"{r['max_drawdown_%']:.1f}%",
                     "Alerts": int(bt.loc["De-risk AI model", "n_alerts"] if random else r["n_alerts"])})
    pd.DataFrame(rows).to_csv(T / "table3_backtest.csv", index=False)


if __name__ == "__main__":
    main()
