"""Prediction of large market moves after a post, with walk-forward validation.

Models (Lectures 2 and 3):
  logit_market : logistic regression on market-state features only (what the market already tells us)
  logit_text   : logistic regression with ridge penalty on text features only (what reading the post tells us)
  logit_announce: market state + the two announcement-detector features only (a parsimonious text model)
  logit_full   : logistic regression with ridge (L2) penalty on market + all text features
  rf_full      : random forest (bagging of deep trees, random feature subsets)
  xgb_full     : gradient boosting (shallow trees in sequence, early stopping)

Validation (Lectures 2 and 5): expanding window, one test month at a time. The model is trained
on every event before the test month minus an embargo, so training always precedes testing and
no rolling input overlaps the test period. PCA of the embeddings is fitted inside each training
set, never on test data.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config as C


def market_cols(df):
    base = [c for c in df.columns if c.startswith(("pre_logvol_", "pre_ret_"))]
    return base + ["vix_prev", "minute_of_day", "dow", "events_prev_24h", "n_posts"]


def text_cols(df):
    return [c for c in df.columns if c.startswith(("topic_", "len_", "caps_", "exclam", "has_", "tone", "action_", "announce_"))] + ["share_repost"]


def add_pca(train_emb, test_emb, k=C.N_PCA):
    pca = PCA(n_components=k, random_state=C.RANDOM_STATE).fit(train_emb)
    names = [f"emb_pc{i+1}" for i in range(k)]
    return (pd.DataFrame(pca.transform(train_emb), columns=names),
            pd.DataFrame(pca.transform(test_emb), columns=names), pca)


def make_model(name):
    if name.startswith("logit"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    if name.startswith("mlp"):
        # small feed-forward neural network (Lecture 6): two hidden layers, L2 penalty, early stopping
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2,
                             early_stopping=True, validation_fraction=0.2, max_iter=500,
                             random_state=C.RANDOM_STATE))
    if name.startswith("rf"):
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt",
                                      n_jobs=-1, random_state=C.RANDOM_STATE)
    if name.startswith("xgb"):
        return XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=3, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                             eval_metric="logloss", early_stopping_rounds=50,
                             random_state=C.RANDOM_STATE, n_jobs=2)
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, Xte):
    m = make_model(name)
    if name.startswith("xgb"):
        # early stopping on the most recent 20% of the training period (a validation fold)
        cut = int(len(Xtr) * 0.8)
        m.fit(Xtr.iloc[:cut], ytr.iloc[:cut], eval_set=[(Xtr.iloc[cut:], ytr.iloc[cut:])], verbose=False)
    else:
        m.fit(Xtr, ytr)
    return m, m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1]


def walk_forward(ev: pd.DataFrame, emb: np.ndarray, target: str, models=None):
    """Out-of-sample probabilities for every event from FIRST_TEST_MONTH onwards."""
    models = models or ["logit_market", "logit_text", "logit_announce", "logit_full", "rf_full", "xgb_full"]
    ev = ev.reset_index(drop=True)
    month = ev["day"].dt.to_period("M")
    test_months = sorted(m for m in month.unique() if m >= pd.Period(C.FIRST_TEST_MONTH))
    mk, tx = market_cols(ev), text_cols(ev)
    preds, thresholds = [], []
    for tm in test_months:
        te = month == tm
        start = tm.to_timestamp()
        tr = ev["day"] < start - pd.Timedelta(days=C.EMBARGO_DAYS)
        if te.sum() == 0 or ev.loc[tr, target].sum() < 10:
            continue
        ptr, pte, _ = add_pca(emb[tr.values], emb[te.values])
        base_tr = ev.loc[tr].reset_index(drop=True)
        base_te = ev.loc[te].reset_index(drop=True)
        out = base_te[["ts", "day", target]].copy()
        out["month"] = str(tm)
        for name in models:
            small = name.endswith(("market", "announce"))
            cols = (mk if name.endswith("market") else mk + ["action_language", "announce_sim"] if name.endswith("announce")
                    else tx if name.endswith("text") else mk + tx)
            Xtr = base_tr[cols].copy(); Xte = base_te[cols].copy()
            if not small:
                Xtr = pd.concat([Xtr, ptr], axis=1); Xte = pd.concat([Xte, pte], axis=1)
            Xtr, Xte = Xtr.astype(float), Xte.astype(float)
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
            _, p_te, p_tr = fit_predict(name, Xtr, base_tr[target], Xte)
            out[f"p_{name}"] = p_te
            # alert threshold chosen on TRAINING predictions only
            out[f"thr_{name}"] = np.quantile(p_tr, C.ALERT_QUANTILE)
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def score_table(pred: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    y = pred[target]
    for c in [c for c in pred.columns if c.startswith("p_")]:
        p = pred[c]
        rows.append({"model": c[2:], "AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
                     "Brier": brier_score_loss(y, p), "base_rate": y.mean(), "n": len(y)})
    return pd.DataFrame(rows)


def block_bootstrap_auc_diff(pred, target, a, b, n_boot=1000, seed=C.RANDOM_STATE):
    """AUC(a) - AUC(b) with a 95% interval from resampling whole days (keeps intraday dependence)."""
    rng = np.random.default_rng(seed)
    days = pred["day"].unique()
    groups = {d: g for d, g in pred.groupby("day")}
    diffs = []
    for _ in range(n_boot):
        s = pd.concat([groups[d] for d in rng.choice(days, len(days), replace=True)])
        if s[target].nunique() < 2:
            continue
        diffs.append(roc_auc_score(s[target], s[f"p_{a}"]) - roc_auc_score(s[target], s[f"p_{b}"]))
    diffs = np.array(diffs)
    full = roc_auc_score(pred[target], pred[f"p_{a}"]) - roc_auc_score(pred[target], pred[f"p_{b}"])
    return {"diff": full, "lo": np.quantile(diffs, 0.025), "hi": np.quantile(diffs, 0.975),
            "p_le_0": float((diffs <= 0).mean())}


def interpret(ev, emb, target, split_date, groups=True):
    """Train XGBoost before split_date, explain it on later data.

    Group permutation importance (Lecture 3): shuffle a whole family of features at once on the
    test set and measure the fall in AUC. SHAP values explain individual predictions.
    """
    ev = ev.reset_index(drop=True)
    tr = ev["day"] < pd.Timestamp(split_date) - pd.Timedelta(days=C.EMBARGO_DAYS)
    te = ev["day"] >= pd.Timestamp(split_date)
    ptr, pte, _ = add_pca(emb[tr.values], emb[te.values])
    cols = market_cols(ev) + text_cols(ev)
    Xtr = pd.concat([ev.loc[tr, cols].reset_index(drop=True), ptr], axis=1)
    Xte = pd.concat([ev.loc[te, cols].reset_index(drop=True), pte], axis=1)
    Xtr, Xte = Xtr.astype(float), Xte.astype(float)
    med = Xtr.median(); Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
    ytr, yte = ev.loc[tr, target].reset_index(drop=True), ev.loc[te, target].reset_index(drop=True)
    m, p, _ = fit_predict("xgb_full", Xtr, ytr, Xte)
    base = roc_auc_score(yte, p)
    fam = {
        "Market state (pre-event volatility, VIX, time)": market_cols(ev),
        "Announcement detector": ["action_language", "announce_sim"],
        "Topic flags": [c for c in cols if c.startswith("topic_")],
        "Embeddings (PCA)": list(ptr.columns),
        "Tone (FinBERT)": [c for c in cols if c.startswith("tone")],
        "Style (caps, length, !)": [c for c in cols if c.startswith(("len_", "caps_", "exclam", "has_"))] + ["share_repost"],
    }
    rng = np.random.default_rng(C.RANDOM_STATE)
    rows = []
    for name, fc in fam.items():
        fc = [c for c in fc if c in Xte]
        drops = []
        for _ in range(20):
            Xp = Xte.copy()
            idx = rng.permutation(len(Xp))
            Xp[fc] = Xp[fc].values[idx]
            drops.append(base - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))
        rows.append({"group": name, "auc_drop": np.mean(drops), "sd": np.std(drops)})
    imp = pd.DataFrame(rows).sort_values("auc_drop", ascending=False)
    return m, Xte, yte, p, base, imp


GRIDS = {
    "rf_full": [{"min_samples_leaf": l, "max_features": f} for l in (10, 20, 50) for f in ("sqrt", 0.3)],
    "xgb_full": [{"max_depth": d, "learning_rate": lr} for d in (2, 3, 4) for lr in (0.03, 0.1)],
}


def tuned_walk_forward(ev, emb, target, names=("rf_full", "xgb_full")):
    """Walk-forward with hyperparameters chosen inside each training set (Lecture 3).

    For every test month, each grid point is fitted on the first 80% of the training events and
    scored (AUC) on the most recent 20%, a validation fold that precedes the test month. The best
    point is refitted on the whole training set and used once on the test month.
    """
    ev = ev.reset_index(drop=True)
    month = ev["day"].dt.to_period("M")
    test_months = sorted(m for m in month.unique() if m >= pd.Period(C.FIRST_TEST_MONTH))
    cols = market_cols(ev) + text_cols(ev)
    preds, chosen = [], []
    for tm in test_months:
        te = month == tm
        tr = ev["day"] < tm.to_timestamp() - pd.Timedelta(days=C.EMBARGO_DAYS)
        if te.sum() == 0 or ev.loc[tr, target].sum() < 10:
            continue
        ptr, pte, _ = add_pca(emb[tr.values], emb[te.values])
        Xtr = pd.concat([ev.loc[tr, cols].reset_index(drop=True), ptr], axis=1).astype(float)
        Xte = pd.concat([ev.loc[te, cols].reset_index(drop=True), pte], axis=1).astype(float)
        med = Xtr.median(); Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
        ytr = ev.loc[tr, target].reset_index(drop=True)
        cut = int(len(Xtr) * 0.8)
        out = ev.loc[te, ["ts", "day", target]].reset_index(drop=True)
        for name in names:
            best, best_auc = None, -1
            for params in GRIDS[name]:
                m = make_model(name); m.set_params(**params)
                if ytr.iloc[cut:].nunique() < 2:
                    break
                if name.startswith("xgb"):
                    c2 = int(cut * 0.8)
                    m.fit(Xtr.iloc[:c2], ytr.iloc[:c2], eval_set=[(Xtr.iloc[c2:cut], ytr.iloc[c2:cut])], verbose=False)
                else:
                    m.fit(Xtr.iloc[:cut], ytr.iloc[:cut])
                auc = roc_auc_score(ytr.iloc[cut:], m.predict_proba(Xtr.iloc[cut:])[:, 1])
                if auc > best_auc:
                    best, best_auc = params, auc
            m = make_model(name); m.set_params(**(best or {}))
            if name.startswith("xgb"):
                m.fit(Xtr.iloc[:cut], ytr.iloc[:cut], eval_set=[(Xtr.iloc[cut:], ytr.iloc[cut:])], verbose=False)
            else:
                m.fit(Xtr, ytr)
            out[f"p_{name}_tuned"] = m.predict_proba(Xte)[:, 1]
            chosen.append({"month": str(tm), "model": name, **(best or {}), "val_auc": best_auc})
        preds.append(out)
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)
