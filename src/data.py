"""Load, clean and split the TripAdvisor review data.

Pipeline (each step is one function, so the notebook can show it step by step)::

    raw = load_raw()                 # download once, cache as parquet
    df = clean(raw)                  # drop incomplete rows, add the label
    df = add_clean_text(df)          # remove rating phrases (leakage, E3)
    train, val, test = split_by_hotel(df)
    save_splits(train, val, test)

The split is grouped by hotel, so every hotel appears in exactly one of
train / validation / test. This answers the proposal's question "how well does
the model do on hotels it never saw?".
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config

# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
RAW_CACHE = config.DATA_RAW / "tripadvisor.parquet"


def load_raw(use_cache: bool = True) -> pd.DataFrame:
    """Return the full raw dataset as a DataFrame.

    The first call downloads the data from Hugging Face with the ``datasets``
    package and stores a parquet copy in ``data/raw/``. Later calls read the
    local copy, which is much faster (and works offline on JupyterHub).

    Parameters
    ----------
    use_cache:
        If True and the parquet copy exists, read it instead of downloading.

    Returns
    -------
    pandas.DataFrame
        One row per review with columns such as ``hotel_id``, ``user_id``,
        ``review``, ``overall``, the five aspect ratings and ``stay_year``.
    """
    if use_cache and RAW_CACHE.exists():
        return pd.read_parquet(RAW_CACHE)

    # Imported here so the rest of the module works without `datasets`.
    from datasets import load_dataset

    ds = load_dataset(config.HF_DATASET, split="train")
    df = ds.to_pandas()
    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_CACHE, index=False)
    return df


def make_synthetic(n_reviews: int = 2_000, n_hotels: int = 80, seed: int = config.SEED) -> pd.DataFrame:
    """Create a small fake dataset with the same columns as the real one.

    Used only by the tests and for a quick smoke run of the notebook
    (``PMML_SYNTHETIC=1``). Numbers produced on it mean nothing and must
    never be reported as results.

    Parameters
    ----------
    n_reviews:
        Number of fake reviews.
    n_hotels:
        Number of fake hotels (needed for the grouped split).
    seed:
        Random seed.
    """
    rng = np.random.default_rng(seed)
    aspects = rng.integers(1, 6, size=(n_reviews, len(config.ASPECTS))).astype(float)
    # Overall rating loosely follows the mean aspect rating plus noise.
    overall = np.clip(np.round(aspects.mean(axis=1) + 1 + rng.normal(0, 0.7, n_reviews)), 1, 5)
    good = ["great", "clean", "friendly", "perfect", "lovely", "comfortable"]
    bad = ["dirty", "noisy", "rude", "small", "broken", "expensive"]
    neutral = ["hotel", "room", "breakfast", "staff", "location", "night"]
    texts = []
    for r in overall:
        pool = good if r >= 4 else bad
        words = list(rng.choice(pool, 4)) + list(rng.choice(neutral, 6))
        if rng.random() < 0.1:  # sprinkle in leaking phrases for E3
            words.append(f"{int(r)} stars")
        texts.append(" ".join(words))
    df = pd.DataFrame(aspects, columns=config.ASPECTS)
    df[config.TARGET_SOURCE] = overall
    df[config.TEXT_COL] = texts
    df[config.HOTEL_COL] = rng.integers(0, n_hotels, n_reviews)
    df[config.USER_COL] = [f"u{i}" for i in rng.integers(0, n_reviews // 3, n_reviews)]
    df[config.YEAR_COL] = rng.integers(2003, 2013, n_reviews)
    return df


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep complete reviews and add the binary label.

    A review is kept only if it has an overall rating, all five aspect
    ratings and non-empty text. Using the same rows for every feature set
    keeps the comparison in RQ1 fair: (a), (b) and (c) are scored on
    exactly the same reviews.

    Parameters
    ----------
    df:
        Raw data from :func:`load_raw`.

    Returns
    -------
    pandas.DataFrame
        A copy with column ``config.LABEL`` (1 = 5 stars, 0 = 1-4 stars).
    """
    required = [config.TARGET_SOURCE, *config.ASPECTS, config.TEXT_COL, config.HOTEL_COL]
    out = df.dropna(subset=required).copy()
    out = out[out[config.TEXT_COL].str.strip().str.len() > 0]
    out[config.LABEL] = (out[config.TARGET_SOURCE] == config.POSITIVE_RATING).astype(int)
    return out.reset_index(drop=True)


# Phrases that state the rating outright, e.g. "5 stars", "five-star",
# "10/10", "4 out of 5". Note: "4 star hotel" (hotel class) is removed too,
# because the model cannot tell it apart from a rating; E3 measures the effect.
_NUM = r"(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)"
RATING_PATTERNS = [
    rf"\b{_NUM}\s*(?:/|out\s+of)\s*{_NUM}\b",  # 10/10, 4 out of 5
    rf"\b{_NUM}[\s-]*stars?\b",                 # 5 stars, five-star
]
_RATING_RE = re.compile("|".join(RATING_PATTERNS), flags=re.IGNORECASE)


def remove_rating_phrases(text: str) -> str:
    """Remove phrases that state a rating from one review.

    >>> remove_rating_phrases("Lovely stay, 10/10 and five stars!")
    'Lovely stay, and !'
    """
    cleaned = _RATING_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def add_clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``text_raw`` (original) and overwrite the text column with the cleaned text.

    Keeping ``text_raw`` lets E3 train text models with and without the
    rating phrases and report the size of the drop.
    """
    out = df.copy()
    out["text_raw"] = out[config.TEXT_COL]
    out[config.TEXT_COL] = out[config.TEXT_COL].map(remove_rating_phrases)
    return out


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_by_hotel(
    df: pd.DataFrame,
    fractions: tuple[float, float, float] = config.SPLIT_FRACTIONS,
    seed: int = config.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split reviews into train / validation / test, grouped by hotel.

    Two :class:`~sklearn.model_selection.GroupShuffleSplit` passes: first
    train vs rest, then rest into validation vs test. Fractions refer to
    hotels, so the review counts are close to, but not exactly, 70/15/15.

    Returns
    -------
    (train, val, test):
        Three DataFrames with no hotel in common.
    """
    train_frac, val_frac, test_frac = fractions
    groups = df[config.HOTEL_COL]

    gss = GroupShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    train_idx, rest_idx = next(gss.split(df, groups=groups))
    train, rest = df.iloc[train_idx], df.iloc[rest_idx]

    val_share = val_frac / (val_frac + test_frac)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_share, random_state=seed)
    val_idx, test_idx = next(gss2.split(rest, groups=rest[config.HOTEL_COL]))
    val, test = rest.iloc[val_idx], rest.iloc[test_idx]

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Write the three splits to ``data/processed/`` as parquet files."""
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(config.DATA_PROCESSED / f"{name}.parquet", index=False)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the splits written by :func:`save_splits`."""
    return tuple(pd.read_parquet(config.DATA_PROCESSED / f"{n}.parquet") for n in ("train", "val", "test"))


def summarize(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Return a small table with size, hotel count and 5-star share per split."""
    rows = []
    for name, part in [("train", train), ("val", val), ("test", test)]:
        rows.append(
            {
                "split": name,
                "reviews": len(part),
                "hotels": part[config.HOTEL_COL].nunique(),
                "five_star_share": part[config.LABEL].mean(),
            }
        )
    return pd.DataFrame(rows)
