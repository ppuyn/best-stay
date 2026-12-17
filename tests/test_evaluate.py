"""Checks for src/evaluate.py."""

import numpy as np
import pandas as pd

from src import evaluate


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    pred = np.where(rng.random(400) < 0.8, y, 1 - y)
    est, lo, hi = evaluate.bootstrap_ci(evaluate.macro_f1, y, pred, n_boot=200)
    assert lo <= est <= hi


def test_cluster_bootstrap_runs():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    groups = rng.integers(0, 20, 300)
    est, lo, hi = evaluate.bootstrap_ci(evaluate.macro_f1, y, y, groups=groups, n_boot=50)
    assert est == lo == hi == 1.0


def test_kendall_tau_identical_rankings_agree():
    imp = pd.Series([5, 4, 3, 2, 1], index=list("abcde"), dtype=float)
    mat = evaluate.kendall_tau_matrix({"m1": imp, "m2": imp * 2, "m3": imp + 1})
    assert np.allclose(mat.values, 1.0)
    assert evaluate.models_agree(mat)


def test_kendall_tau_reversed_rankings_disagree():
    imp = pd.Series([5, 4, 3, 2, 1], index=list("abcde"), dtype=float)
    reversed_imp = pd.Series(imp.values[::-1], index=imp.index)
    mat = evaluate.kendall_tau_matrix({"m1": imp, "m2": reversed_imp})
    assert not evaluate.models_agree(mat)


def test_text_adds_rule():
    assert evaluate.text_adds(gain=0.02, low=0.005)
    assert not evaluate.text_adds(gain=0.005, low=0.001)   # gain below 1 point
    assert not evaluate.text_adds(gain=0.02, low=-0.001)   # CI includes 0
