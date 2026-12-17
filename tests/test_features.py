"""Checks for src/features.py: shapes and names of the three feature sets."""

import pytest

from src import config, data, features


@pytest.fixture(scope="module")
def splits():
    df = data.add_clean_text(data.clean(data.make_synthetic(1_500)))
    return data.split_by_hotel(df)


@pytest.mark.parametrize("kind", features.FEATURE_SETS)
def test_shapes_match(splits, kind):
    train, val, test = splits
    fs = features.build_features(train, val, test, kind)
    assert fs.X_train.shape[0] == len(train)
    assert fs.X_val.shape[0] == len(val)
    assert fs.X_test.shape[0] == len(test)
    assert fs.X_train.shape[1] == len(fs.feature_names) == fs.X_test.shape[1]


def test_ratings_set_is_the_five_aspects(splits):
    fs = features.build_features(*splits, "ratings")
    assert fs.feature_names == config.ASPECTS


def test_both_is_ratings_plus_text(splits):
    r = features.build_features(*splits, "ratings")
    t = features.build_features(*splits, "text")
    b = features.build_features(*splits, "both")
    assert len(b.feature_names) == len(r.feature_names) + len(t.feature_names)
