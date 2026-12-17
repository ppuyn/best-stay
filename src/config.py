"""Project-wide settings: paths, random seed and pre-registered thresholds.

Every number that decides an answer to a research question lives here, so the
thresholds are fixed *before* any experiment runs (see the proposal,
"Research questions and success criteria"). Change them only with a note in
the README explaining why.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# Hugging Face dataset id (Li et al., 2013, re-packaged by jniimi).
HF_DATASET = "jniimi/tripadvisor-review-rating"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
# The five aspect ratings used as feature set (a).
ASPECTS = ["cleanliness", "value", "location", "rooms", "sleep_quality"]

# Column names in the raw data.
TARGET_SOURCE = "overall"   # overall star rating, 1-5
TEXT_COL = "review"         # title + text combined
HOTEL_COL = "hotel_id"
USER_COL = "user_id"
YEAR_COL = "stay_year"

# Binary label: 1 if the overall rating is 5 stars, else 0.
LABEL = "is_five_star"
POSITIVE_RATING = 5

# Hotel-grouped split fractions (train / validation / test).
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 20_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 5

# --------------------------------------------------------------------------
# Success criteria (fixed before running experiments)
# --------------------------------------------------------------------------
# RQ1: text "adds" if (c) beats (a) by at least this many macro-F1 points
# (1 point = 0.01) and the 95% bootstrap CI of the gain excludes 0.
MIN_TEXT_GAIN_F1 = 0.01
CI_LEVEL = 0.95
N_BOOTSTRAP = 1_000

# RQ2: models "agree" if every pairwise Kendall's tau between their aspect
# rankings is at least this value.
TAU_AGREE = 0.6
TOP_N_WORDS = 20

# RQ3: an aspect "differs" between subgroups if its SHAP gap has a CI that
# excludes 0, or its rank moves by at least this many places.
MIN_RANK_SHIFT = 2
FREQUENT_REVIEWER_MIN = 5      # >= 5 reviews = frequent, exactly 1 = one-time
MIN_SUBGROUP_TEST_SIZE = 1_000  # smaller groups are merged and flagged

# --------------------------------------------------------------------------
# Explanation
# --------------------------------------------------------------------------
# Kernel SHAP (MLP) is slow, so it runs on a fixed sample of test reviews.
SHAP_SAMPLE_SIZE = 2_000
KERNEL_SHAP_BACKGROUND = 100
