"""From the text of a post to numbers a model can use.

Three layers, from the simplest to the richest:
 1. Style features: length, share of capital letters, exclamation marks, numbers, $ and % signs.
 2. Topic flags: dictionaries of market-relevant words (tariffs, the Fed, oil, China, ...).
 3. Language models, both trained before the sample starts, so they cannot "remember" the
    market reaction to any post in it (no look-ahead bias):
      - MiniLM sentence embeddings (384 numbers per text), later compressed with PCA;
      - FinBERT, a financial-sentiment classifier, for tone (positive / negative).
    Embeddings capture WHAT a post is about but not its direction ("raise" vs "cut" tariffs
    look alike), which is why tone and topic flags are added.
"""
import os
import warnings

import numpy as np
import pandas as pd

from . import config as C

# the dictionaries use groups only for alternatives; pandas warns about them needlessly
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

TOPICS = {
    "tariffs_trade": r"\btariff|\btrade deal|\bimport|\bexport|\bduties\b|\btrade war|\breciprocal",
    "china": r"\bchina\b|\bchinese\b|\bxi\b|\bbeijing",
    "fed_rates": r"\bfed\b|federal reserve|\bpowell\b|interest rate|\brates?\b|\binflation|\bwarsh\b",
    "energy_oil": r"\boil\b|\bgas\b|\bopec|\benergy|\bdrill|\bgasoline|\bcrude",
    "geopolitics": r"\biran\b|\bisrael|\brussia|\bukraine|\bputin|\bwar\b|\bmilitary|\bstrike|\bnuclear|\bvenezuela|\bhamas|\bgaza",
    "markets_stocks": r"\bstock|\bmarket|\bdow\b|\bnasdaq|\bs&p|\bwall street|\binvest|\bbuy\b",
    "companies_tech": r"\bapple\b|\bnvidia|\bintel\b|\btesla|\bamazon|\bgoogle|\bmicrosoft|\bmeta\b|\bchip|\bsemiconductor|\bai\b|artificial intelligence|\bsupercomput",
    "crypto": r"\bcrypto|\bbitcoin|\bstablecoin|\bdigital asset|\bblockchain",
    "fiscal_dollar": r"\bdollar\b|\bdebt\b|\bdeficit|\btreasury|\bbudget|\btax(es)?\b|\bbig beautiful bill",
}


# Language that announces a concrete policy action, as opposed to opinion, praise or attacks.
ACTION = (r"effective immediately|\bhereby\b|i have (authorized|directed|instructed|ordered|signed|decided)|"
          r"(will|are|am) (be )?(imposing|raising|lowering|cutting|terminating|pausing)|will (not )?be imposing|"
          r"\b\d+(\.\d+)?\s?% (tariff|duty)|tariffs? (of|at|to) \d|\bpause\b|sanctions? on|executive order|"
          r"\bi am firing\b|\bterminat(e|ing)\b|cease-?fire|deal has been (reached|made|signed)|"
          r"we have (reached|agreed|signed)|agreement has been|will be (charged|paid|levied)")

# Generic examples of market-relevant announcements. They describe types of action, not specific
# events, and were written before looking at market reactions. Each post gets its highest cosine
# similarity to these sentences in the MiniLM embedding space.
PROTOTYPES = [
    "I am hereby raising tariffs on imports from this country, effective immediately.",
    "I have authorized a pause on the tariffs and a lower rate during the negotiation period.",
    "We have reached a trade deal with this country and tariffs will be reduced.",
    "The United States will impose sanctions and export controls on this country.",
    "Our military has conducted strikes and will respond to this attack.",
    "A ceasefire agreement has been reached and the war will end.",
    "The Federal Reserve chairman must cut interest rates now or be replaced.",
    "I have signed an executive order that will change this industry.",
    "Oil and gas prices will come down because of the action I am taking.",
    "This company will pay a special fee to the government to sell its chips abroad.",
]


def action_features(text: pd.Series, emb: np.ndarray) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    proto = model.encode(PROTOTYPES, normalize_embeddings=True)
    sim = emb @ proto.T
    return pd.DataFrame({
        "action_language": text.str.lower().str.contains(ACTION, regex=True).astype(int),
        "announce_sim": sim.max(axis=1),
    }, index=text.index)


def style_features(text: pd.Series) -> pd.DataFrame:
    letters = text.str.count(r"[A-Za-z]").clip(lower=1)
    return pd.DataFrame({
        "len_words": np.log1p(text.str.split().str.len()),
        "caps_share": text.str.count(r"[A-Z]") / letters,
        "exclam": np.log1p(text.str.count("!")),
        "has_number": text.str.contains(r"\d").astype(int),
        "has_pct_or_usd": text.str.contains(r"%|\$").astype(int),
    }, index=text.index)


def topic_flags(text: pd.Series) -> pd.DataFrame:
    low = text.str.lower()
    out = pd.DataFrame({f"topic_{k}": low.str.contains(v, regex=True).astype(int) for k, v in TOPICS.items()},
                       index=text.index)
    out["topic_any_market"] = out.max(axis=1)
    return out


def _key(text):
    import hashlib
    return hashlib.md5("\n".join(text).encode()).hexdigest()[:10]


def embeddings(text: pd.Series, cache_name="emb_minilm.npy", batch_size=64) -> np.ndarray:
    """Cached by a hash of the texts, so a change in the events never reuses stale vectors."""
    path = C.DATA_PROC / cache_name.replace(".npy", f"_{_key(text)}.npy")
    if path.exists() and not os.environ.get("RECOMPUTE_TEXT"):
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    e = model.encode(text.tolist(), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    np.save(path, e)
    return e


def finbert_tone(text: pd.Series, cache_name="tone_finbert.csv", batch_size=32) -> pd.DataFrame:
    """P(positive) - P(negative) from FinBERT, on the first 512 tokens of each event text."""
    path = C.DATA_PROC / cache_name.replace(".csv", f"_{_key(text)}.csv")
    if path.exists() and not os.environ.get("RECOMPUTE_TEXT"):
        t = pd.read_csv(path)
        t.index = text.index
        return t
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.TONE_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(C.TONE_MODEL).eval()
    labels = [mdl.config.id2label[i].lower() for i in range(mdl.config.num_labels)]
    probs = []
    with torch.no_grad():
        for i in range(0, len(text), batch_size):
            enc = tok(text.iloc[i:i + batch_size].tolist(), truncation=True, max_length=256,
                      padding=True, return_tensors="pt")
            probs.append(torch.softmax(mdl(**enc).logits, -1).numpy())
    p = pd.DataFrame(np.vstack(probs), columns=[f"p_{l}" for l in labels], index=text.index)
    out = pd.DataFrame({"tone": p["p_positive"] - p["p_negative"], "tone_neutral": p["p_neutral"]}, index=text.index)
    out.to_csv(path, index=False)
    return out
