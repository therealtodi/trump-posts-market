"""Download, clean and group Donald Trump's Truth Social posts.

Source: CNN's public archive of the account, refreshed every five minutes.
Timestamps are in UTC with millisecond precision and are converted to New York time.
"""
import html
import re

import pandas as pd

from . import config as C

URL_RE = re.compile(r"https?://\S+")
TAG_RE = re.compile(r"<[^>]+>")


def download_posts(force: bool = False) -> pd.DataFrame:
    """Download the archive once and cache it in data/raw."""
    path = C.DATA_RAW / "truth_archive.csv"
    if force or not path.exists():
        pd.read_csv(C.POSTS_URL).to_csv(path, index=False)
    return pd.read_csv(path)


def clean_text(raw) -> str:
    if not isinstance(raw, str):
        return ""
    import ftfy
    txt = ftfy.fix_text(html.unescape(TAG_RE.sub(" ", raw)))     # repairs "â€™"-type encoding errors
    txt = URL_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def prepare_posts(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per post with clean text, New York timestamp and simple flags.

    Engagement counts (replies, reblogs, likes) are deliberately dropped: they are measured
    after the post and would leak future information into the model.
    """
    df = raw.copy()
    df["ts"] = pd.to_datetime(df["created_at"], utc=True, format="mixed").dt.tz_convert(C.TZ)
    df = df[(df.ts >= pd.Timestamp(C.SAMPLE_START, tz=C.TZ)) & (df.ts < pd.Timestamp(C.SAMPLE_END, tz=C.TZ))]
    df["is_repost"] = df["content"].fillna("").str.startswith("RT")
    df["has_media"] = df["media"].fillna("[]").str.len() > 2
    df["text"] = df["content"].map(clean_text).str.replace(r"^RT:?\s*", "", regex=True)
    df = df[df["text"].str.len() >= C.MIN_TEXT_CHARS]
    df = df.drop_duplicates(subset=["text", "ts"]).sort_values("ts")
    return df[["id", "ts", "text", "is_repost", "has_media", "url"]].reset_index(drop=True)


def group_bursts(posts: pd.DataFrame, minutes: int = C.BURST_MINUTES) -> pd.DataFrame:
    """Merge posts written in quick succession into a single event.

    Trump often posts several messages within minutes. Treating each one as an independent
    event would overlap the measurement windows and double-count the same market move.
    An event starts with a post and absorbs the posts written within `minutes` of that FIRST
    post. Anchoring on the first post (not on the previous one) stops long chains: a sequence of
    posts every 20 minutes from midnight to 10 a.m. becomes several events, not one, so a
    morning announcement is not hidden inside an overnight burst.
    Its text is the concatenation of the posts in the burst, its time is the first post.
    """
    p = posts.sort_values("ts").reset_index(drop=True).copy()
    ids, start, cur = [], None, -1
    for t in p.ts:
        if start is None or (t - start) > pd.Timedelta(minutes=minutes):
            cur += 1
            start = t
        ids.append(cur)
    p["event_id"] = ids
    ev = p.groupby("event_id").agg(
        ts=("ts", "first"),
        text=("text", lambda s: " ".join(s)),
        n_posts=("text", "size"),
        share_repost=("is_repost", "mean"),
        has_media=("has_media", "max"),
        url=("url", "first"),
    ).reset_index()
    return ev
