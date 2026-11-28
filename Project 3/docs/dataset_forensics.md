# Dataset Forensics — `Dataset.csv`

Programmatic audit performed before any modeling decision. This is the
source of truth for every cleaning/target choice made in `src/data/clean.py`
and `src/features/engineer.py`.

## Structure

- **File:** `Dataset.csv` (copied to `data/netflix_titles.csv`)
- **Shape:** 8,790 rows × 10 columns
- **Columns / dtypes:** `show_id`(object), `type`(object), `title`(object),
  `director`(object), `country`(object), `date_added`(object),
  `release_year`(int64), `rating`(object), `duration`(object), `listed_in`(object)
- No `cast` or `description` columns exist in this export.

## Data quality

- **Null (NaN) counts:** 0 across all columns.
- **Missing-as-placeholder:** `director` uses the literal string `"Not Given"`
  in 2,588 rows (29.44%); `country` uses it in 287 rows (3.27%). Treated as
  missing and normalized to `"Unknown"` — not left as a spurious category
  named "Not Given" and not deleted.
- **Full duplicate rows:** 0.
- **Duplicate titles (by `title` only, different `show_id`):** 3 pairs —
  same title/type/country/year, most plausibly regional catalog entries or
  minor data-entry duplication. Not dropped: `show_id` differs, so they are
  not exact duplicates, and removing them would need an assumption the data
  doesn't support.
- **Duration format:** 100% of rows match `^\d+\s+(min|Season|Seasons)$` —
  no malformed values.
- **`date_added` parse failures:** 0 out of 8,790.
- **`date_added` year earlier than `release_year`:** 14 rows. Minor upstream
  inconsistency (e.g. remastered/re-released titles); not deleted — the
  derived `catalog_age_at_add` feature is clipped at 0 instead of producing
  a nonsensical negative age.
- **Numeric outliers:** movie durations range from very short (a handful of
  shorts, 3–19 min) to the legitimately long *Black Mirror: Bandersnatch*
  (312 min, an interactive film). Both ends are real content, not entered
  in error — not removed.

## Target analysis (`rating`)

Raw class distribution (14 classes):

| Rating | Count | % |
|---|---:|---:|
| TV-MA | 3,207 | 36.48% |
| TV-14 | 2,160 | 24.57% |
| TV-PG | 863 | 9.82% |
| R | 799 | 9.09% |
| PG-13 | 490 | 5.58% |
| TV-Y7 | 334 | 3.80% |
| TV-Y | 307 | 3.49% |
| PG | 287 | 3.27% |
| TV-G | 220 | 2.50% |
| NR | 79 | 0.90% |
| G | 41 | 0.47% |
| TV-Y7-FV | 6 | 0.07% |
| NC-17 | 3 | 0.03% |
| UR | 3 | 0.03% |

**Decisions:**
- `NC-17` (3) and `UR` (3) dropped — 6 rows total (0.07% of data). With only
  3 samples, neither a stratified train/test split nor `StratifiedKFold`
  (which needs at least *k* samples per class) can treat these reliably;
  any reported metric on them would be statistical noise, not signal.
- `TV-Y7-FV` (6) merged into `TV-Y7` — it is the TV-Y7 age tier with a
  "Fantasy Violence" content descriptor suffix, not an independently
  meaningful maturity rating.
- Resulting **11-class** target used throughout. Multi-class classification
  is fully implemented — the task was never silently collapsed to binary.

## Feature analysis

| Column | Role | Notes |
|---|---|---|
| `show_id` | identifier | excluded — no generalizable signal |
| `title` | identifier | excluded — 8,784 unique values (near-100% cardinality); using it would memorize rather than generalize |
| `type` | categorical, used | Movie / TV Show — legitimately predictive (see pattern note below), not leakage |
| `director` | high-cardinality categorical | 4,528 unique values; raw name excluded from the model (would overfit / risk memorizing specific titles), reduced to a `director_known` binary flag instead |
| `country` | categorical, used | grouped: countries with <20 occurrences in the training split folded into `"Other"` to control cardinality (86 raw unique values) |
| `date_added` | datetime, used | parsed into `added_year`, `added_month`, and a derived catalog-age feature |
| `release_year` | numeric, used | as-is, plus a derived content-age feature |
| `duration` | text, used | numeric value parsed out; unit (min vs. season) is redundant with `type` |
| `listed_in` | multi-label categorical, used | comma-separated genres, exploded into per-genre binary flags for genres occurring ≥40 times in training |
| `rating` | **target** | see above |

**No leakage-prone columns identified.** No column is derived from or
correlated with `rating` by construction; no target statistics are used in
feature engineering; the genre/country vocabularies used for encoding are
fit on the training split only.

**Pattern worth noting (not leakage):** MPAA-family ratings (`G, PG, PG-13,
NC-17, UR`) appear exclusively on Movies in this dataset; TV Parental
Guidelines ratings (`TV-Y, TV-Y7, TV-G, TV-PG, TV-14, TV-MA`) appear on both
Movies and TV Shows. This makes `type` an unusually informative feature, but
it is legitimate input data available at prediction time, not something
derived from the answer.
