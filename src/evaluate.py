"""Metrics, bootstrap confidence intervals and ranking agreement.

RQ1 uses macro-F1 and PR-AUC with 95% bootstrap CIs; the "text adds" test
uses a paired bootstrap of the macro-F1 gain (c) - (a). RQ2 uses Kendall's
tau between the models' aspect rankings.

Bootstrap resampling is done by **hotel** (cluster bootstrap) when hotel ids
are given, because reviews of the same hotel are not independent and the
test set is defined by hotels.
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from src import config


# --------------------------------------------------------------------------
# Point metrics
# --------------------------------------------------------------------------
def macro_f1(y_true, y_pred) -> float:
    """Macro-averaged F1 over the two classes (5-star and not 5-star)."""
    return float(f1_score(y_true, y_pred, average="macro"))


def pr_auc(y_true, y_score) -> float:
    """Area under the precision-recall curve for the 5-star class (average precision)."""
    return float(average_precision_score(y_true, y_score))


def scores(y_true, y_pred, y_score) -> dict[str, float]:
    """Return macro-F1 and PR-AUC in one dict."""
    return {"macro_f1": macro_f1(y_true, y_pred), "pr_auc": pr_auc(y_true, y_score)}


def confusion(y_true, y_pred) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame (rows = true, columns = predicted)."""
    labels = ["not 5", "5 stars"]
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]), index=labels, columns=labels)


def best_threshold(y_true, y_score, grid: np.ndarray | None = None) -> float:
    """Pick the decision threshold that maximises macro-F1 (use on validation only)."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    f1s = [macro_f1(y_true, (y_score >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------
def _group_index(groups: np.ndarray) -> list[np.ndarray]:
    """Row indices of each group, computed once per bootstrap."""
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def _resample_indices(n: int, group_rows: list[np.ndarray] | None, rng: np.random.Generator) -> np.ndarray:
    """Indices of one bootstrap sample, resampling whole groups if given."""
    if group_rows is None:
        return rng.integers(0, n, n)
    chosen = rng.integers(0, len(group_rows), len(group_rows))
    return np.concatenate([group_rows[i] for i in chosen])


def bootstrap_ci(
    metric: Callable[..., float],
    *arrays: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = config.N_BOOTSTRAP,
    level: float = config.CI_LEVEL,
    seed: int = config.SEED,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of ``metric(*arrays)``.

    Parameters
    ----------
    metric:
        Function taking the arrays, e.g. ``macro_f1(y_true, y_pred)``.
    *arrays:
        Arrays of equal length, resampled together.
    groups:
        Optional cluster ids (hotel ids) for a cluster bootstrap.

    Returns
    -------
    (estimate, low, high)
    """
    arrays = [np.asarray(a) for a in arrays]
    group_rows = None if groups is None else _group_index(np.asarray(groups))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = _resample_indices(len(arrays[0]), group_rows, rng)
        stats.append(metric(*[a[idx] for a in arrays]))
    alpha = (1 - level) / 2
    low, high = np.quantile(stats, [alpha, 1 - alpha])
    return float(metric(*arrays)), float(low), float(high)


def paired_gain_ci(
    y_true, pred_a, pred_c, groups=None, **kwargs
) -> tuple[float, float, float]:
    """Paired bootstrap CI of macro-F1(pred_c) - macro-F1(pred_a).

    Used for RQ1: text "adds" if the gain is >= ``config.MIN_TEXT_GAIN_F1``
    and the CI excludes 0.
    """

    def gain(y, a, c):
        return macro_f1(y, c) - macro_f1(y, a)

    return bootstrap_ci(gain, y_true, pred_a, pred_c, groups=groups, **kwargs)


def text_adds(gain: float, low: float) -> bool:
    """Apply the pre-registered RQ1 rule to a gain and the lower CI bound."""
    return gain >= config.MIN_TEXT_GAIN_F1 and low > 0


# --------------------------------------------------------------------------
# Ranking agreement (RQ2)
# --------------------------------------------------------------------------
def kendall_tau_matrix(importances: dict[str, pd.Series]) -> pd.DataFrame:
    """Pairwise Kendall's tau between models' importance scores.

    Parameters
    ----------
    importances:
        ``{model_name: Series indexed by aspect with mean |SHAP|}``.

    Returns
    -------
    pandas.DataFrame
        Symmetric matrix of tau values with 1 on the diagonal.
    """
    names = list(importances)
    mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b in combinations(names, 2):
        common = importances[a].index.intersection(importances[b].index)
        tau, _ = kendalltau(importances[a][common], importances[b][common])
        mat.loc[a, b] = mat.loc[b, a] = tau
    return mat


def models_agree(tau_matrix: pd.DataFrame) -> bool:
    """RQ2 rule: True if every pairwise tau is at least ``config.TAU_AGREE``."""
    off_diag = tau_matrix.values[~np.eye(len(tau_matrix), dtype=bool)]
    return bool((off_diag >= config.TAU_AGREE).all())
