"""Build the three feature sets compared in RQ1.

(a) ``"ratings"``  the five aspect ratings, standardised
(b) ``"text"``     TF-IDF unigrams and bigrams of the review text
(c) ``"both"``     (a) and (b) side by side

All transformers are fitted on the training split only and then applied to
validation and test, so no information from held-out hotels leaks into the
features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src import config

FEATURE_SETS = ("ratings", "text", "both")


@dataclass
class FeatureSet:
    """Feature matrices for one feature set, plus the names of the columns.

    Attributes
    ----------
    kind:
        ``"ratings"``, ``"text"`` or ``"both"``.
    X_train, X_val, X_test:
        Matrices (dense for ratings, sparse CSR otherwise).
    feature_names:
        One name per column, e.g. ``"cleanliness"`` or ``"text:friendly staff"``.
    """

    kind: str
    X_train: np.ndarray | sparse.csr_matrix
    X_val: np.ndarray | sparse.csr_matrix
    X_test: np.ndarray | sparse.csr_matrix
    feature_names: list[str]


def make_vectorizer() -> TfidfVectorizer:
    """Return the TF-IDF vectorizer with the settings from ``config``."""
    return TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        sublinear_tf=True,      # dampens very frequent words in long reviews
        strip_accents="unicode",
        lowercase=True,
    )


def build_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    kind: str,
    text_col: str = config.TEXT_COL,
) -> FeatureSet:
    """Fit the transformers for ``kind`` on ``train`` and transform all splits.

    Parameters
    ----------
    train, val, test:
        Splits from :func:`src.data.split_by_hotel`.
    kind:
        One of :data:`FEATURE_SETS`.
    text_col:
        Text column to vectorise. Use ``"text_raw"`` for the E3 leakage run.

    Returns
    -------
    FeatureSet
    """
    if kind not in FEATURE_SETS:
        raise ValueError(f"kind must be one of {FEATURE_SETS}, got {kind!r}")

    parts_train, parts_val, parts_test, names = [], [], [], []

    if kind in ("ratings", "both"):
        scaler = StandardScaler()
        parts_train.append(scaler.fit_transform(train[config.ASPECTS]))
        parts_val.append(scaler.transform(val[config.ASPECTS]))
        parts_test.append(scaler.transform(test[config.ASPECTS]))
        names += list(config.ASPECTS)

    if kind in ("text", "both"):
        vec = make_vectorizer()
        parts_train.append(vec.fit_transform(train[text_col]))
        parts_val.append(vec.transform(val[text_col]))
        parts_test.append(vec.transform(test[text_col]))
        names += [f"text:{t}" for t in vec.get_feature_names_out()]

    if kind == "ratings":
        # Small and dense: keep as a NumPy array.
        return FeatureSet(kind, parts_train[0], parts_val[0], parts_test[0], names)

    # Stack dense ratings and sparse text into one sparse matrix.
    def stack(parts):
        return sparse.hstack([sparse.csr_matrix(p) for p in parts], format="csr")

    return FeatureSet(kind, stack(parts_train), stack(parts_val), stack(parts_test), names)
