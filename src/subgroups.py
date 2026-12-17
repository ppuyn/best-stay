"""Subgroup definitions for RQ3 / experiment E5.

Three comparisons, all on the test split:

(a) popular vs rarely reviewed hotels: top vs bottom quartile of review count
(b) stay year
(c) frequent (>= 5 reviews) vs one-time reviewers

Review counts are computed on the full cleaned data (all splits), because
"popular" is a property of the hotel, not of our split. Groups with fewer
than ``config.MIN_SUBGROUP_TEST_SIZE`` test reviews are merged (stay years)
or flagged (other comparisons), as the proposal says.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, evaluate, explain


def hotel_popularity(full: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Label each test review "popular", "rare" or NaN (middle two quartiles).

    Parameters
    ----------
    full:
        All cleaned reviews (train + val + test), to count reviews per hotel.
    test:
        The test split to label.
    """
    counts = full.groupby(config.HOTEL_COL).size()
    q1, q3 = counts.quantile([0.25, 0.75])
    per_hotel = pd.Series(np.nan, index=counts.index, dtype=object)
    per_hotel[counts <= q1] = "rare"
    per_hotel[counts >= q3] = "popular"
    return test[config.HOTEL_COL].map(per_hotel)


def reviewer_type(full: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Label each test review "frequent", "one-time" or NaN (2-4 reviews)."""
    counts = full.groupby(config.USER_COL).size()
    n = test[config.USER_COL].map(counts)
    out = pd.Series(np.nan, index=test.index, dtype=object)
    out[n >= config.FREQUENT_REVIEWER_MIN] = "frequent"
    out[n == 1] = "one-time"
    return out


def stay_year(test: pd.DataFrame, min_size: int = config.MIN_SUBGROUP_TEST_SIZE) -> pd.Series:
    """Label each test review with its stay year, merging small years.

    Years are merged with their neighbours (oldest first) until every group has
    at least ``min_size`` reviews. Labels look like ``"2003-2006"`` or ``"2010"``.
    """
    years = test[config.YEAR_COL]
    counts = years.value_counts().sort_index()
    labels, bucket, size = {}, [], 0
    for year, c in counts.items():
        bucket.append(year)
        size += c
        if size >= min_size:
            name = str(bucket[0]) if len(bucket) == 1 else f"{bucket[0]}-{bucket[-1]}"
            labels.update({y: name for y in bucket})
            bucket, size = [], 0
    if bucket:  # leftover small years join the last group
        last = list(dict.fromkeys(labels.values()))[-1] if labels else None
        if last is None:
            name = f"{bucket[0]}-{bucket[-1]}"
        else:
            first = last.split("-")[0]
            name = f"{first}-{bucket[-1]}"
            labels = {y: (name if v == last else v) for y, v in labels.items()}
        labels.update({y: name for y in bucket})
    return years.map(labels)


def add_subgroups(full: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Return ``test`` with columns ``popularity``, ``reviewer`` and ``year_group``."""
    out = test.copy()
    out["popularity"] = hotel_popularity(full, test)
    out["reviewer"] = reviewer_type(full, test)
    out["year_group"] = stay_year(test)
    return out


def size_report(test_with_groups: pd.DataFrame) -> pd.DataFrame:
    """Count test reviews per subgroup and flag groups below the minimum size."""
    rows = []
    for col in ("popularity", "reviewer", "year_group"):
        for group, n in test_with_groups[col].value_counts().items():
            rows.append({"comparison": col, "group": group, "n_test": n, "too_small": n < config.MIN_SUBGROUP_TEST_SIZE})
    return pd.DataFrame(rows)


def compare_two_groups(
    test_with_groups: pd.DataFrame,
    column: str,
    group_a: str,
    group_b: str,
    model_name: str,
    model,
    fs,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Run the RQ3 comparison for one model and one pair of subgroups.

    Computes SHAP values separately for the test rows of each group (capped at
    ``config.SHAP_SAMPLE_SIZE`` per group), the aspect ranking per group,
    the SHAP-gap CIs, the rank shifts and macro-F1 per group.

    Parameters
    ----------
    test_with_groups:
        Output of :func:`add_subgroups` (same row order as ``fs.X_test``).
    column:
        ``"popularity"``, ``"reviewer"`` or ``"year_group"``.
    group_a, group_b:
        The two group labels to compare, e.g. ``"popular"`` and ``"rare"``.
    model_name, model, fs:
        The fitted model and the :class:`~src.features.FeatureSet` it used.
    y_test, y_pred:
        True labels and the model's predictions on the full test split.

    Returns
    -------
    dict
        ``{"aspects": DataFrame, "macro_f1": dict, "sizes": dict}`` where the
        aspects table has the gap CI, both ranks and the "differs" flags.
    """
    values, f1s, sizes = {}, {}, {}
    for g in (group_a, group_b):
        rows = np.flatnonzero((test_with_groups[column] == g).values)
        sizes[g] = len(rows)
        f1s[g] = evaluate.macro_f1(y_test[rows], y_pred[rows])
        sample = rows[explain.sample_rows(rows.reshape(-1, 1))]
        values[g] = explain.shap_values(model_name, model, fs.X_train[: config.SHAP_SAMPLE_SIZE], fs.X_test[sample])

    gap = explain.shap_gap_ci(values[group_a], values[group_b], fs.feature_names)
    ranks = explain.rank_shifts(
        explain.aspect_ranking(explain.mean_abs_shap(values[group_a], fs.feature_names)),
        explain.aspect_ranking(explain.mean_abs_shap(values[group_b], fs.feature_names)),
    )
    table = gap.join(ranks)
    table["differs"] = table["differs_by_gap"] | table["differs_by_rank"]
    return {"aspects": table, "macro_f1": f1s, "sizes": sizes}
