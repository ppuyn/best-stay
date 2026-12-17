"""Model builders and small hyperparameter grids for the four model families.

Each builder returns an *unfitted* scikit-learn compatible classifier.
Class imbalance (check the 5-star share with ``data.summarize``) is handled
with class weights where the model supports them.
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src import config

MODEL_NAMES = ("logreg", "random_forest", "xgboost", "mlp")

# Small grids, searched on the validation split (see src.train). Keep them
# small: 4 models x 3 feature sets x grid size runs add up quickly.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "logreg": {"C": [0.1, 1.0, 10.0]},  # inverse regularisation strength
    "random_forest": {"max_depth": [None, 30], "min_samples_leaf": [1, 5]},
    "xgboost": {"max_depth": [4, 8], "learning_rate": [0.1, 0.3]},
    "mlp": {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-4, 1e-3]},
}


def positive_weight(y: np.ndarray) -> float:
    """Return (#negatives / #positives), the usual weight for the positive class."""
    y = np.asarray(y)
    pos = y.sum()
    return float((len(y) - pos) / pos) if pos else 1.0


def build_model(name: str, y_train: np.ndarray | None = None, **params):
    """Return an unfitted classifier.

    Parameters
    ----------
    name:
        One of :data:`MODEL_NAMES`, or ``"majority"`` for the E1 baseline.
    y_train:
        Training labels. Needed by XGBoost to set ``scale_pos_weight``.
    **params:
        Hyperparameters that override the defaults (e.g. from the grid).

    Notes
    -----
    scikit-learn's ``MLPClassifier`` has no class weights. We train it on the
    unweighted data and rely on macro-F1 for evaluation; if the MLP predicts
    the majority class too often, tune the decision threshold on validation
    (see :func:`src.evaluate.best_threshold`).
    """
    seed = config.SEED
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        params = dict(params)
        C = params.pop("C", 1.0)
        defaults = dict(class_weight="balanced", max_iter=2_000, solver="lbfgs", random_state=seed)
        # scikit-learn >= 1.10 replaces C with alpha = 1 / C; support both.
        if "alpha" in LogisticRegression().get_params():
            defaults["alpha"] = 1.0 / C
        else:
            defaults["C"] = C
        return LogisticRegression(**{**defaults, **params})
    if name == "random_forest":
        defaults = dict(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        return RandomForestClassifier(**{**defaults, **params})
    if name == "xgboost":
        spw = positive_weight(y_train) if y_train is not None else 1.0
        defaults = dict(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        return XGBClassifier(**{**defaults, **params})
    if name == "mlp":
        defaults = dict(
            hidden_layer_sizes=(64,),
            alpha=1e-4,
            early_stopping=True,   # holds out 10% of train to stop early
            max_iter=200,
            random_state=seed,
        )
        return MLPClassifier(**{**defaults, **params})
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES} or 'majority'")
