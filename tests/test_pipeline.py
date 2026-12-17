"""Smoke test: the whole pipeline runs on synthetic data (numbers are meaningless)."""

from src import config, data, evaluate, explain, features, subgroups, train


def test_end_to_end_on_synthetic_data():
    df = data.add_clean_text(data.clean(data.make_synthetic(1_200)))
    tr, va, te = data.split_by_hotel(df)
    y_tr, y_va, y_te = (p[config.LABEL].values for p in (tr, va, te))
    fsets = {k: features.build_features(tr, va, te, k) for k in ("ratings", "both")}
    small = {
        "logreg": {"C": [1.0]},
        "random_forest": {"max_depth": [5]},
        "xgboost": {"max_depth": [3]},
        "mlp": {"hidden_layer_sizes": [(8,)]},
    }
    table, runs = train.run_grid(
        fsets, y_tr, y_va, y_te, model_names=tuple(small), grids=small,
        test_groups=te[config.HOTEL_COL].values, verbose=False,
    )
    assert len(table) == 8
    assert table["macro_f1"].between(0, 1).all()

    # SHAP for each model on the ratings set (kernel SHAP kept tiny).
    fs = fsets["ratings"]
    imps = {}
    for name in ("logreg", "random_forest", "xgboost", "mlp"):
        rows = explain.sample_rows(fs.X_test, n=20)
        vals = explain.shap_values(name, runs[(name, "ratings")].model, fs.X_train[:50], fs.X_test[rows])
        assert vals.shape == (len(rows), len(fs.feature_names))
        imps[name] = explain.aspect_importance(explain.mean_abs_shap(vals, fs.feature_names))
    tau = evaluate.kendall_tau_matrix(imps)
    assert tau.shape == (4, 4)

    # Top words from a linear model on the "both" set.
    fb = fsets["both"]
    rows = explain.sample_rows(fb.X_test, n=50)
    vals = explain.shap_values("logreg", runs[("logreg", "both")].model, fb.X_train[:100], fb.X_test[rows])
    words = explain.top_words(vals, fb.feature_names, n=5)
    assert len(words) == 5

    groups = subgroups.add_subgroups(df, te)
    assert {"popularity", "reviewer", "year_group"} <= set(groups.columns)
