"""Source package for the "What makes the best stay?" project.

The notebook ``experiments.ipynb`` imports the modules in this package and
keeps only short calls in its cells, so all logic is documented and tested here.

Modules
-------
config      Paths, random seed and the thresholds fixed in the proposal.
data        Loading, cleaning, leakage removal and the hotel-grouped split.
features    Feature sets (a) aspect ratings, (b) TF-IDF text, (c) both.
models      Model builders and small hyperparameter grids.
train       Grid search on the validation set and the E2 experiment grid.
evaluate    Macro-F1, PR-AUC, bootstrap CIs and Kendall's tau.
explain     SHAP values, aspect rankings and top words (E4).
subgroups   Subgroup definitions for RQ3 (E5).
"""
