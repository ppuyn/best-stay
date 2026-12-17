# What makes the best stay?

Course project for **Programming for Modern Machine Learning**, group *Supervised Learning 2* (Han Dai, Phuong Uyen Pham, Amira Bessadi).

We predict whether a hotel review/feedback gives **5 stars** and explain the models to find which hotel aspects and words drive a top rating. Every model is evaluated on hotels it never saw during training.

## Research questions

| RQ | Question | Measure | Answered when |
|---|---|---|---|
| **RQ1 Prediction** | How well do logistic regression, random forest, XGBoost and an MLP predict a 5-star review from (a) the five aspect ratings, (b) the review text, (c) both? How much does text add? | Macro-F1 and PR-AUC on held-out hotels, 95% bootstrap CIs | All 12 runs beat the majority baseline; text "adds" if (c) beats (a) by ≥ 1 macro-F1 point with a CI excluding 0 |
| **RQ2 Drivers** | Which aspects (cleanliness, value, location, rooms, sleep quality) and which words drive a 5-star prediction, and do the models agree? | Mean \|SHAP\| per aspect and word; Kendall's τ between models | Models "agree" if every pairwise τ ≥ 0.6 |
| **RQ3 Differences** | Does aspect importance change between popular and rarely reviewed hotels, stay years, and frequent and one-time reviewers? | RQ2 ranking and macro-F1 per subgroup | An aspect "differs" if its SHAP gap CI excludes 0 or its rank moves ≥ 2 places |

All thresholds live in [`src/config.py`](src/config.py) and are fixed before running experiments.

## Experiments

| Exp | RQ | Setup | Notebook section |
|---|---|---|---|
| E1 Baselines | RQ1 | Majority class; one-aspect logistic regression | `E1` |
| E2 Grid | RQ1 | 4 models × 3 feature sets, scored once on test | `E2` |
| E3 Leakage | RQ1 | Text models with vs without rating phrases ("5 stars", "10/10") | `E3` |
| E4 Drivers | RQ2 | SHAP on each model's run; top words; τ | `E4` |
| E5 Subgroups | RQ3 | E4 per subgroup | `E5` |

## Data

201,295 TripAdvisor reviews from Hugging Face [`jniimi/tripadvisor-review-rating`](https://huggingface.co/datasets/jniimi/tripadvisor-review-rating) (Li, Ott & Cardie, 2013). `src.data.load_raw()` downloads the data on first use and caches it in `data/raw/`. The data is not committed to git.

* **Label:** overall rating = 5 vs 1 to 4.
* **Rows:** reviews with an overall rating, all five aspect ratings and text, so every feature set is scored on the same reviews.
* **Split:** 70 / 15 / 15 by hotel (`GroupShuffleSplit`), so no hotel appears in two splits.
* **Leakage:** phrases that state a rating are removed from the text; `text_raw` keeps the original for E3.

## Setup

### Locally or on JupyterHub.nrw (uv)

```bash
git clone https://github.com/ppuyn/best-stay.git
cd best-stay
uv sync                 # creates .venv with the locked dependencies
uv run pytest           # quick checks, about 20 s
uv run jupyter lab      # open experiments.ipynb
```

On JupyterHub, register the environment as a kernel once:
`uv run python -m ipykernel install --user --name best-stay`.

### Colab

```python
!git clone https://github.com/ppuyn/best-stay.git
%cd best-stay
!pip install -q shap xgboost datasets
```

The repo is private, so on Colab clone with a personal access token or upload a zip of the repo.

## How to run

Open `experiments.ipynb` and run all cells. Two switches in the setup cell:

* `SYNTHETIC` (or `PMML_SYNTHETIC=1`) runs everything on a small fake dataset in under a minute. Use it to check the code; its numbers mean nothing. Its outputs go to the git-ignored `results/synthetic/`.
* `SAMPLE_FRAC` trains on a fraction of the reviews while developing. Use `1.0` for the final run.

Tables are saved to `results/tables/`, figures to `results/figures/`.

## Repository layout

```
best-stay/
├── README.md
├── pyproject.toml / uv.lock   # dependencies (uv)
├── experiments.ipynb          # submitted notebook: E1–E5, thin cells calling src/
├── src/
│   ├── config.py              # paths, seed, pre-registered thresholds
│   ├── data.py                # load, clean, leakage removal, hotel-grouped split
│   ├── features.py            # (a) ratings, (b) TF-IDF text, (c) both
│   ├── models.py              # LogReg, RandomForest, XGBoost, MLP + grids
│   ├── train.py               # validation grid search, E2 grid
│   ├── evaluate.py            # macro-F1, PR-AUC, cluster-bootstrap CIs, Kendall's τ
│   ├── explain.py             # SHAP, aspect rankings, top words, gap CIs
│   └── subgroups.py           # RQ3 subgroups and comparisons
├── tests/                     # pytest checks + synthetic end-to-end run
├── notebooks/                 # scratch EDA (not submitted)
├── data/raw, data/processed   # git-ignored
└── results/tables, figures
```

## Working together

* `main` is protected: work on a branch and merge through a pull request that the other person reviews.
* Branch names: `exp/e2-grid`, `exp/e3-leakage`, `fix/split-seed`, `docs/readme`.
* There is one issue per research question; link PRs to them (`Closes #1`).
* Keep notebook cells short and put logic in `src/` with docstrings and a test where it is cheap.
* CI (`.github/workflows/tests.yml`) runs the tests and the notebook on synthetic data on every PR.
* Don't commit data or large outputs. Commit result tables and the final figures.

## Submission

Zip `src/`, `experiments.ipynb` and `README.md` (plus `pyproject.toml` and `uv.lock` so the environment can be rebuilt).

## Timeline

Data, split, E1 and E3 by 4 Jan · E2 by 11 Jan (supervision meeting) · E4 by 18 Jan · E5 and report by 29 Jan · presentation 4 Feb.

## Reference

Li, J., Ott, M., & Cardie, C. (2013). Identifying manipulated offerings on review portals. *EMNLP 2013*, 1933–1942. [aclanthology.org/D13-1199](https://aclanthology.org/D13-1199/)
