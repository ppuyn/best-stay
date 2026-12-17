"""SHAP explanations for E4 (RQ2) and E5 (RQ3).

Explainer per model family, as in the proposal:

* logistic regression -> ``shap.LinearExplainer``
* random forest, XGBoost -> ``shap.TreeExplainer``
* MLP -> ``shap.KernelExplainer`` on a fixed sample of test reviews

The main outputs are mean absolute SHAP values per feature, from which we get
the aspect ranking (RQ2), the top words, and per-subgroup rankings (RQ3).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap
from scipy import sparse

from src import config


def sample_rows(X, n: int = config.SHAP_SAMPLE_SIZE, seed: int = config.SEED) -> np.ndarray:
    """Fixed random row indices (the same sample for every model)."""
    n_rows = X.shape[0]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(n, n_rows), replace=False))


def _to_dense(X) -> np.ndarray:
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def _positive_class(values) -> np.ndarray:
    """Return SHAP values for the 5-star class, whatever shape the explainer returned."""
    if isinstance(values, list):  # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[..., 1]
    return values


def shap_values(model_name: str, model, X_background, X_explain) -> np.ndarray:
    """Compute SHAP values for the 5-star class.

    Parameters
    ----------
    model_name:
        ``"logreg"``, ``"random_forest"``, ``"xgboost"`` or ``"mlp"``.
    model:
        A fitted model from :mod:`src.train`.
    X_background:
        Rows from the *training* split used as the reference distribution.
    X_explain:
        Rows to explain (e.g. the fixed test sample from :func:`sample_rows`).

    Returns
    -------
    numpy.ndarray
        Shape ``(n_rows, n_features)``.
    """
    if model_name == "logreg":
        masker = shap.maskers.Independent(X_background, max_samples=X_background.shape[0])
        explainer = shap.LinearExplainer(model, masker)
        return _positive_class(explainer.shap_values(X_explain))

    if model_name in ("random_forest", "xgboost"):
        # Tree explainers want dense input; X_explain is a sample, so this fits in memory.
        explainer = shap.TreeExplainer(model)
        return _positive_class(explainer.shap_values(_to_dense(X_explain)))

    if model_name == "mlp":
        n_features = X_explain.shape[1]
        if n_features > 200:
            warnings.warn(
                f"Kernel SHAP on {n_features} features will be very slow. The proposal's "
                "fallback: explain the MLP on the ratings-only set, or use a smaller sample.",
                stacklevel=2,
            )
        # A small random background keeps kernel SHAP affordable.
        background = shap.sample(_to_dense(X_background), config.KERNEL_SHAP_BACKGROUND, random_state=config.SEED)

        def f(x):
            return model.predict_proba(x)[:, 1]

        explainer = shap.KernelExplainer(f, background)
        return np.asarray(explainer.shap_values(_to_dense(X_explain), silent=True))

    raise ValueError(f"No explainer for model {model_name!r}")


def mean_abs_shap(values: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Mean |SHAP| per feature, sorted from most to least important."""
    imp = pd.Series(np.abs(values).mean(axis=0), index=feature_names)
    return imp.sort_values(ascending=False)


def aspect_importance(importance: pd.Series) -> pd.Series:
    """Keep only the five aspects (for feature sets "ratings" and "both")."""
    return importance.reindex(config.ASPECTS).dropna().sort_values(ascending=False)


def aspect_ranking(importance: pd.Series) -> pd.Series:
    """Rank of each aspect (1 = most important)."""
    imp = aspect_importance(importance)
    return pd.Series(np.arange(1, len(imp) + 1), index=imp.index)


def top_words(values: np.ndarray, feature_names: list[str], n: int = config.TOP_N_WORDS) -> pd.DataFrame:
    """Top ``n`` text features by mean |SHAP|, with the sign of their mean effect.

    A positive ``mean_shap`` means the word pushes towards a 5-star prediction.
    """
    names = np.asarray(feature_names)
    is_text = np.char.startswith(names.astype(str), "text:")
    vals = values[:, is_text]
    df = pd.DataFrame(
        {
            "word": [w.removeprefix("text:") for w in names[is_text]],
            "mean_abs_shap": np.abs(vals).mean(axis=0),
            "mean_shap": vals.mean(axis=0),
        }
    )
    return df.sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)


def rank_shifts(rank_a: pd.Series, rank_b: pd.Series) -> pd.DataFrame:
    """Compare two aspect rankings (RQ3): rank in each group and the shift.

    ``differs_by_rank`` applies the pre-registered rule
    (shift >= ``config.MIN_RANK_SHIFT``). The SHAP-gap CI part of the RQ3 rule
    is computed with :func:`src.evaluate.bootstrap_ci` on the per-row values.
    """
    df = pd.DataFrame({"rank_a": rank_a, "rank_b": rank_b})
    df["shift"] = (df["rank_a"] - df["rank_b"]).abs()
    df["differs_by_rank"] = df["shift"] >= config.MIN_RANK_SHIFT
    return df


def shap_gap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    feature_names: list[str],
    n_boot: int = config.N_BOOTSTRAP,
    level: float = config.CI_LEVEL,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Bootstrap CI of the gap in mean |SHAP| per aspect between two subgroups.

    Each group is resampled independently. ``differs_by_gap`` is True when
    the CI excludes 0 (first half of the RQ3 rule).
    """
    names = np.asarray(feature_names)
    cols = [int(np.flatnonzero(names == a)[0]) for a in config.ASPECTS if a in names]
    a = np.abs(values_a[:, cols])
    b = np.abs(values_b[:, cols])
    rng = np.random.default_rng(seed)
    gaps = np.empty((n_boot, len(cols)))
    for i in range(n_boot):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        gaps[i] = a[ia].mean(axis=0) - b[ib].mean(axis=0)
    alpha = (1 - level) / 2
    low, high = np.quantile(gaps, [alpha, 1 - alpha], axis=0)
    df = pd.DataFrame(
        {"gap": a.mean(axis=0) - b.mean(axis=0), "low": low, "high": high},
        index=names[cols],
    )
    df["differs_by_gap"] = (df["low"] > 0) | (df["high"] < 0)
    return df
