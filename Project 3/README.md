# CineVault — Audience Rating Intelligence

A production-style multi-class classification system that predicts the audience
rating category (G, PG, PG-13, R, TV-Y, TV-Y7, TV-G, TV-PG, TV-14, TV-MA, NR)
of a Netflix-style title from its own metadata. Built end-to-end from the
uploaded dataset — every metric in this README and in the application comes
from actual training/evaluation runs, not fabricated placeholders.

**This is a classification product, not a recommender.** It does not do
similarity search or "you may also like" — it predicts one label from a
fixed set of rating classes for a single title's attributes.

---

## 1. Problem statement

> Predict the audience rating category of Netflix content using content
> attributes.

The target is the dataset's own `rating` column. This is a genuinely hard
multi-class problem: unlike genre or popularity prediction, a title's rating
depends heavily on content that isn't present in this dataset (dialogue,
violence, themes) — only structural metadata is available (type, country,
runtime, genre tags, catalog history). The results below are reported
honestly, including where the model struggles.

## 2. Dataset

- **Source:** `Dataset.csv`, uploaded by the user (copied to `data/netflix_titles.csv`)
- **Shape:** 8,790 rows × 10 columns: `show_id, type, title, director, country, date_added, release_year, rating, duration, listed_in`
- **No `cast` / `description` columns** — unlike some public Netflix datasets, this schema does not include them, so no feature engineering assumes they exist.

### Data quality findings (from programmatic audit, see `src/data/clean.py`)

| Finding | Detail |
|---|---|
| Missing values (as NaN) | 0 — but `director` (29.4%) and `country` (3.3%) use the literal placeholder `"Not Given"` |
| Full duplicate rows | 0 |
| Duplicate titles | 3 pairs (different `show_id`, same title — e.g. regional re-releases), not deduplicated |
| `rating` classes | 14 raw classes, heavily imbalanced (TV-MA 36.5% → UR 0.03%) |
| Malformed `duration` | 0 — 100% match `\d+ (min|Season|Seasons)` |
| Unparseable `date_added` | 0 |
| `date_added` year < `release_year` | 14 rows (minor upstream inconsistency, not corrected by deletion — see feature engineering) |

### Target class decisions (documented, not silent)

- **Dropped:** `NC-17` (3 rows) and `UR` (3 rows) — too few samples to support
  a stratified train/test split *and* stratified k-fold CV. This is 6 rows
  out of 8,790 (0.07%).
- **Merged:** `TV-Y7-FV` (6 rows) → `TV-Y7`. FV ("Fantasy Violence") is a
  content descriptor suffix on the TV-Y7 age tier, not a distinct maturity
  rating, so treating it as its own class would fragment one age group into
  two labels for no classification-relevant reason.
- **Final:** **11 classes**, 8,784 rows. Multi-class classification is fully
  implemented — no silent collapse to binary.

### An important pattern (not leakage)

MPAA ratings (`G, PG, PG-13, NC-17, UR`) only ever appear on Movies; the TV
Parental Guidelines ratings (`TV-Y, TV-Y7, TV-G, TV-PG, TV-14, TV-MA`) appear
on both Movies and TV Shows. This makes `type` an unusually strong feature —
but it is legitimate, not leakage: `type` is known before rating and any
real user of this system would have it.

## 3. Cleaning & preprocessing

All decisions in `src/data/clean.py` and `src/features/engineer.py`:

- `"Not Given"` / blank-like tokens → explicit `"Unknown"` category (never
  silently dropped)
- Rating class pruning/merging as above
- Preprocessing (imputation, one-hot encoding) is a `sklearn` `ColumnTransformer`
  fit **only on the training split**, saved inside the final pipeline — the
  test set never influences any transformation.
- Genre and country vocabularies (for one-hot/multi-hot encoding) are also
  fit on the training split only (`fit_vocab()` in `src/features/engineer.py`).

## 4. Feature engineering

| Feature | Type | Source |
|---|---|---|
| `type` | categorical | raw |
| `country_grouped` | categorical | raw `country`, rare countries (<20 occurrences in train) folded into `"Other"` |
| `release_year` | numeric | raw |
| `duration_value` | numeric | parsed from `duration` (the unit — min vs. season — is redundant with `type` and not separately encoded) |
| `num_genres` | numeric | count of comma-separated `listed_in` entries |
| `genre_*` (39 binary flags) | numeric | multi-hot from `listed_in`, genres occurring ≥40 times in train; rare genres are simply absent (no flag fires) rather than bucketed, since a title can have multiple genres |
| `content_age_years` | numeric | `2021 − release_year`, clipped at 0 |
| `catalog_age_at_add` | numeric | `added_year − release_year`, clipped at 0 (handles the 14 rows noted above without deleting them) |
| `added_month` | numeric | from `date_added` |
| `director_known` | numeric (0/1) | whether `director` is a real name vs. `"Unknown"` — raw `director` itself is excluded as a feature: 4,528 unique values is too high-cardinality to encode without overfitting or leaking specific-title identity |
| `country_known` | numeric (0/1) | same idea for `country` |

`title` and `show_id` are excluded — pure identifiers with no generalizable
signal. No feature is derived from the target.

## 5. Models & hyperparameter tuning

Both models use `class_weight="balanced"` to counter the imbalance.

| Model | Tuning method | Search space |
|---|---|---|
| Decision Tree | `GridSearchCV` (small space, exhaustive is cheap) | `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion` |
| Random Forest | `RandomizedSearchCV`, 25 iterations (space too large for a full grid to be worth the compute) | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `criterion` |

Both use `StratifiedKFold`, scored on **macro F1**. Fold count is chosen
dynamically as `min(5, smallest_training_class_count)` — with the current
data this resolves to 5 folds (smallest training class = 33 rows).

## 6. Results (actual, from `artifacts/metrics.json`)

Train: 7,027 rows · Test: 1,757 rows (stratified 80/20 split, seed 42)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (weighted) | **Macro F1** |
|---|---:|---:|---:|---:|---:|
| Decision Tree (baseline) | 46.3% | 0.389 | 0.397 | 0.467 | 0.388 |
| Decision Tree (tuned) | 43.4% | 0.363 | 0.414 | 0.448 | 0.376 |
| **Random Forest (baseline) — selected** | **54.4%** | **0.463** | 0.421 | **0.528** | **0.434** |
| Random Forest (tuned) | 49.9% | 0.403 | 0.509 | 0.502 | 0.434 |

**Selection criterion: macro F1, not accuracy.** The dataset is imbalanced
enough that accuracy alone rewards a model for nailing the big classes
(TV-MA, TV-14) while ignoring small ones. Random Forest (baseline) and
Random Forest (tuned) are statistically tied on macro F1 (0.4344 vs. 0.4339);
baseline is selected as the simpler model with the equal score and higher
weighted F1/accuracy.

**Honest note on tuning:** for both model families, the CV-selected
hyperparameters did *not* improve held-out macro F1 over the untuned
baseline. This is a real result, reported as-is rather than smoothed over —
with several rating classes under 50 samples in the training fold, the CV
signal used for model selection is noisy. This is disclosed rather than hidden.

### Per-class performance (selected model, Random Forest baseline)

| Rating | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| G | 0.800 | 0.500 | 0.615 | 8 |
| NR | 0.000 | 0.000 | 0.000 | 16 |
| PG | 0.640 | 0.561 | 0.598 | 57 |
| PG-13 | 0.462 | 0.429 | 0.444 | 98 |
| R | 0.559 | 0.531 | 0.545 | 160 |
| TV-14 | 0.506 | 0.481 | 0.493 | 432 |
| TV-G | 0.143 | 0.045 | 0.069 | 44 |
| TV-MA | 0.602 | 0.733 | 0.661 | 641 |
| TV-PG | 0.373 | 0.238 | 0.291 | 172 |
| TV-Y | 0.493 | 0.541 | 0.516 | 61 |
| TV-Y7 | 0.520 | 0.574 | 0.545 | 68 |

`NR` and `TV-G` are the weak spots — both are small, and both structurally
overlap with larger neighboring classes (`NR` with `R`/`TV-MA`; `TV-G` with
`G`/`TV-PG`) using only the metadata available here. The full confusion
matrix is in the app's Evaluation tab and in `artifacts/metrics.json`.

## 7. Architecture

```
Dataset.csv → src/data (clean) → src/features (engineer)
    → src/models/train.py → artifacts/*.joblib + *.json
    → api/main.py (FastAPI, loads artifacts once) → frontend (static HTML/JS)
```

**Backend:** FastAPI + scikit-learn + joblib. `GET /health`, `GET /metadata`,
`GET /metrics`, `GET /models`, `POST /predict`. Pydantic validates every
input field (type must be Movie/TV Show, duration must match the expected
pattern, year must be in range). The model is loaded once via an
`lru_cache`d function — **never retrained on startup or per-request.**

**Frontend — an intentional architecture simplification.** The brief's
preferred stack was Next.js + TypeScript + Tailwind + Framer Motion. This
build uses **static HTML/CSS/vanilla JS** instead (`frontend/index.html`,
`style.css`, `app.js`), per the brief's own instruction to prefer the
simpler architecture when it's "significantly more appropriate" and to
avoid overengineering. There is no live deployment target for this
deliverable — it's a local project handed off to run alongside the FastAPI
backend — so a Node build pipeline adds real setup friction (`npm install`,
a dev server, a separate process) without adding capability: the app still
needs the exact same design system, sections, live API calls, charts, and
responsive behavior, and a static file delivers all of that with zero
build step. Chart.js is vendored locally in `frontend/vendor/` rather than
pulled from a CDN, so the app works fully offline. The design still follows
the brief's cinematic dark-theme spec exactly (see below) and was verified
with a real headless-browser render against the live API, including a
mobile viewport — screenshots aren't included in this repo, but the section
below documents what was checked.

**Design system actually used:** near-black background (`#0a0a0c`),
charcoal card surfaces, a single restrained coral accent (`#e5484d`) used
for focus states, the CTA, and the signature "classification card" —
a film-certification-seal-styled card that reveals the predicted rating
with a coral-bordered stamp, confidence, and a probability breakdown.
Type: Fraunces (display serif) for headlines, Inter for body copy, IBM Plex
Mono for data/labels — deliberately not the generic AI-cliché cream/terracotta
or acid-green defaults.

## 8. Installation & running

```bash
# from the project root
pip install -r requirements.txt

# 1. Train (only needs to be run once; re-run any time data/netflix_titles.csv changes)
python -m src.models.train

# 2. Start the API (loads the saved model, does not retrain)
uvicorn api.main:app --reload --port 8000

# 3. In a second terminal, serve the frontend
cd frontend
python -m http.server 5500
# open http://127.0.0.1:5500/index.html
```

Run tests:

```bash
pytest tests/ -v
```

## 9. Project structure

```
project/
├── data/netflix_titles.csv        # the uploaded dataset
├── src/
│   ├── data/clean.py               # loading + cleaning, documented decisions
│   ├── features/engineer.py        # feature engineering, train-only vocab fitting
│   └── models/train.py             # split → preprocess → train → tune → evaluate → persist
├── src/inference/predict.py        # single-source-of-truth inference wrapper
├── api/main.py                     # FastAPI app
├── frontend/                       # static HTML/CSS/JS app (see architecture note above)
│   ├── index.html / style.css / app.js
│   └── vendor/chart.umd.min.js     # vendored, no external CDN dependency
├── artifacts/                      # trained pipeline + real metrics (generated by train.py)
├── tests/                          # pytest: ML pipeline + API
├── requirements.txt
└── README.md
```

## 10. Limitations

- **No text features.** Without `description`/`cast` (not present in this
  dataset), the model cannot see the content itself — only structural
  metadata. This caps achievable accuracy; 54% on an 11-class imbalanced
  problem with pure metadata is a real, defensible result, not a bug.
- **Small classes stay hard.** `NR` (16 test rows) and `TV-G` (44 test rows)
  are the model's weakest spots — genuinely too little data and too much
  overlap with neighboring classes to fix without more signal.
- **`country`/`director` "Unknown" as a category** may itself carry weak
  signal (e.g., older or smaller-market titles are more likely to have a
  missing director) rather than being pure missingness — worth flagging for
  anyone extending this model.
- **Single held-out split**, not full nested cross-validation — reasonable
  for this project's scope, but a repeated stratified CV estimate of the
  test metrics would be more robust for a production deployment.

## 11. Future improvements

- Add `description` text (if a future export includes it) via TF-IDF or
  embeddings — likely the single biggest accuracy lever
- Ensemble/stack Decision Tree + Random Forest + a linear baseline
- Cost-sensitive thresholding per class instead of uniform `class_weight="balanced"`
- Group rare genres into semantic buckets instead of dropping them from the multi-hot vocabulary
