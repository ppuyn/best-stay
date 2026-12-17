"""Checks for src/data.py: label, leakage removal and the grouped split."""

from src import config, data


def test_clean_adds_binary_label():
    df = data.clean(data.make_synthetic(500))
    assert set(df[config.LABEL].unique()) <= {0, 1}
    assert (df[config.LABEL] == (df[config.TARGET_SOURCE] == 5)).all()


def test_rating_phrases_are_removed():
    cases = {
        "Great hotel, 10/10 would return": "Great hotel, would return",
        "Easily five stars.": "Easily .",
        "I give it 4 out of 5": "I give it",
        "a 5-star experience": "a experience",
    }
    for raw, expected in cases.items():
        assert data.remove_rating_phrases(raw) == expected


def test_normal_numbers_are_kept():
    text = "We stayed 3 nights in room 512"
    assert data.remove_rating_phrases(text) == text


def test_split_has_no_hotel_overlap():
    df = data.clean(data.make_synthetic(2_000, n_hotels=100))
    train, val, test = data.split_by_hotel(df)
    h = config.HOTEL_COL
    assert not set(train[h]) & set(val[h])
    assert not set(train[h]) & set(test[h])
    assert not set(val[h]) & set(test[h])
    assert len(train) + len(val) + len(test) == len(df)
