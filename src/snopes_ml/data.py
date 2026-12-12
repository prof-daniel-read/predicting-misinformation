"""Load the Snopes pool, clean it, and split it into training vs held-out items."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from . import DATA_DIR

POOL_PATH = DATA_DIR / "pool_all.csv"

# Length of the normalised prefix used to detect near-duplicate claims.
DUP_PREFIX_CHARS = 60

_QUOTES = {"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"}
_U_ESCAPE = re.compile(r"<U\+([0-9A-Fa-f]{4,6})>")


def clean_text(s: str) -> str:
    """Normalise unicode, straighten quotes, decode R-style <U+XXXX> escapes, squeeze spaces."""
    if not isinstance(s, str):
        return ""
    s = _U_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), s)
    s = unicodedata.normalize("NFKC", s)
    for k, v in _QUOTES.items():
        s = s.replace(k, v)
    return re.sub(r"\s+", " ", s).strip()


def dup_key(s: str) -> str:
    """Lower-case letters/digits only, truncated: claims sharing this key are near-copies."""
    return re.sub(r"[^a-z0-9]", "", s.lower())[:DUP_PREFIX_CHARS]


def load_pool(path=POOL_PATH, keyed_only: bool = True) -> pd.DataFrame:
    """Return the Snopes pool with columns claim, title, rating, url, date, year, label, group.

    label: 1 = TRUE, 0 = FALSE (NaN for unkeyed ratings, dropped when keyed_only).
    group: integer id shared by near-duplicate claims (used for grouped CV).

    The Snopes headline (`title`) is dropped here on purpose: it is written after
    the verdict and gives the answer away, so it must never reach training or testing.
    `rating`/`rating_norm` are kept for reporting only; no feature uses them.
    """
    df = pd.read_csv(path, encoding="utf-8", dtype={"key": "string"})
    df["claim"] = df["claim"].map(clean_text)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["label"] = df["key"].str.upper().map({"TRUE": 1, "FALSE": 0})
    df["group"] = pd.factorize(df["claim"].map(dup_key))[0]
    cols = ["url", "claim", "rating", "rating_norm", "date", "year", "label", "group"]
    df = df[cols]
    if keyed_only:
        df = df[df["label"].notna()].copy()
        df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def split_train_holdout(df: pd.DataFrame, holdout_urls) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the pool into (train, holdout).

    Training also drops any claim that is a near-duplicate of a held-out claim, so
    the model can never have seen a copy of an item humans will judge.
    """
    holdout_urls = set(holdout_urls)
    is_hold = df["url"].isin(holdout_urls)
    missing = holdout_urls - set(df.loc[is_hold, "url"])
    if missing:
        raise ValueError(f"{len(missing)} held-out URLs not found among keyed claims, e.g. {next(iter(missing))}")
    hold_groups = set(df.loc[is_hold, "group"])
    train = df[~is_hold & ~df["group"].isin(hold_groups)].reset_index(drop=True)
    holdout = df[is_hold].reset_index(drop=True)
    return train, holdout
