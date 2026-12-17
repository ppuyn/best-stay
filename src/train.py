"""Training: grid search on the validation split and the E2 experiment grid.

We have a fixed, hotel-grouped validation split, so the grid search fits each
parameter combination on train and scores macro-F1 on validation, instead of
running k-fold cross-validation (which would mix hotels across folds unless
grouped, and would cost k times more). The test split is touched only once,
in :func:`run_grid`, after the best parameters are chosen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src import config, evaluate
from src.features import FeatureSet
from src.models import PARAM_GRIDS, build_model


@dataclass
class RunResult:
    """Outcome of one (model, feature set) run.

    Attributes
    ----------
    model_name, feature_set:
        Which run this is.
    model:
        The fitted estimator with the best validation macro-F1.
    best_params:
        Its hyperparameters.
    val_macro_f1:
        Validation macro-F1 of the best parameters.
    test_pred, test_score:
        Hard predictions and 5-star probabilities on test.
    fit_seconds:
        Wall-clock time of the whole grid search.
    """

    model_name: str
    feature_set: str
    model: object
    best_params: dict
    val_macro_f1: float
    test_pred: np.ndarray = field(repr=False)
    test_score: np.ndarray = field(repr=False)
    fit_seconds: float = 0.0


def predict_score(model, X) -> np.ndarray:
    """Probability of the 5-star class."""
    return model.predict_proba(X)[:, 1]


def grid_search(
    model_name: str,
    fs: FeatureSet,
    y_train: np.ndarray,
    y_val: np.ndarray,
    grid: dict[str, list] | None = None,
    verbose: bool = True,
):
    """Fit every parameter combination on train and keep the best on validation.

    Returns
    -------
    (best_model, best_params, best_val_f1)
    """
    grid = PARAM_GRIDS.get(model_name, {}) if grid is None else grid
    best = (None, None, -np.inf)
    for params in ParameterGrid(grid):
        model = build_model(model_name, y_train=y_train, **params)
        model.fit(fs.X_train, y_train)
        f1 = evaluate.macro_f1(y_val, model.predict(fs.X_val))
        if verbose:
            print(f"  {model_name:14s} {fs.kind:8s} {params} val macro-F1={f1:.4f}")
        if f1 > best[2]:
            best = (model, params, f1)
    return best


def run_one(model_name: str, fs: FeatureSet, y_train, y_val, grid=None, verbose=True) -> RunResult:
    """Grid-search one model on one feature set, then predict test once."""
    start = time.perf_counter()
    model, params, val_f1 = grid_search(model_name, fs, y_train, y_val, grid=grid, verbose=verbose)
    return RunResult(
        model_name=model_name,
        feature_set=fs.kind,
        model=model,
        best_params=params,
        val_macro_f1=val_f1,
        test_pred=model.predict(fs.X_test),
        test_score=predict_score(model, fs.X_test),
        fit_seconds=time.perf_counter() - start,
    )


def run_grid(
    feature_sets: dict[str, FeatureSet],
    y_train,
    y_val,
    y_test,
    model_names: tuple[str, ...],
    test_groups=None,
    grids: dict[str, dict] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str], RunResult]]:
    """Experiment E2: every model on every feature set, scored once on test.

    Parameters
    ----------
    feature_sets:
        ``{"ratings": FeatureSet, "text": ..., "both": ...}``.
    test_groups:
        Hotel ids of the test rows, for cluster-bootstrap CIs.
    grids:
        Optional override of :data:`src.models.PARAM_GRIDS` per model.

    Returns
    -------
    (table, runs)
        ``table`` has one row per run with macro-F1 and PR-AUC and their CIs;
        ``runs`` maps ``(model, feature_set)`` to the :class:`RunResult`.
    """
    grids = grids or {}
    rows, runs = [], {}
    for kind, fs in feature_sets.items():
        for name in model_names:
            res = run_one(name, fs, y_train, y_val, grid=grids.get(name), verbose=verbose)
            runs[(name, kind)] = res
            f1, f1_lo, f1_hi = evaluate.bootstrap_ci(evaluate.macro_f1, y_test, res.test_pred, groups=test_groups)
            ap, ap_lo, ap_hi = evaluate.bootstrap_ci(evaluate.pr_auc, y_test, res.test_score, groups=test_groups)
            rows.append(
                {
                    "model": name,
                    "features": kind,
                    "macro_f1": f1,
                    "macro_f1_low": f1_lo,
                    "macro_f1_high": f1_hi,
                    "pr_auc": ap,
                    "pr_auc_low": ap_lo,
                    "pr_auc_high": ap_hi,
                    "val_macro_f1": res.val_macro_f1,
                    "best_params": res.best_params,
                    "fit_seconds": round(res.fit_seconds, 1),
                }
            )
    return pd.DataFrame(rows), runs


def save_table(df: pd.DataFrame, name: str) -> None:
    """Write a results table to ``results/tables/<name>.csv``."""
    config.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES / f"{name}.csv", index=False)
