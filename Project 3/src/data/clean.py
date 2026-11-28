"""
Data loading + cleaning for the CineVault Audience Rating Classification System.

All decisions below are based on programmatic forensics of the ACTUAL uploaded
dataset (data/netflix_titles.csv, 8790 rows x 10 columns). See
docs/dataset_forensics.md for the full audit that justifies each decision.

Columns present: show_id, type, title, director, country, date_added,
release_year, rating, duration, listed_in.
No columns for cast / description exist in this dataset (unlike some public
Netflix datasets) -- code does NOT assume they exist.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

RAW_PATH = "data/netflix_titles.csv"

# Classes dropped for being statistically unmodelable (< 5 samples; cannot
# support stratified train/test split + stratified k-fold CV). Justified in
# docs/dataset_forensics.md.
DROP_RATING_CLASSES = {"NC-17", "UR"}

# TV-Y7-FV (6 rows) is the TV-Y7 age tier with a "Fantasy Violence" content
# descriptor suffix -- it is not a distinct maturity tier, so it is folded
# into TV-Y7 rather than treated as its own class.
RATING_MERGE_MAP = {"TV-Y7-FV": "TV-Y7"}

PLACEHOLDER_TOKENS = {"not given", "unknown", "n/a", "na", "none", ""}


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> "tuple[pd.DataFrame, dict]":
    """Apply only the transformations justified by the actual data audit."""
    df = df.copy()

    # ---- whitespace / casing normalization (defensive; audit found the
    # data already reasonably consistent, but this guards future data) ----
    str_cols = df.select_dtypes(include="object").columns
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()

    # ---- normalize known missing-value placeholders to NaN, then to an
    # explicit "Unknown" category (never silently drop rows for this) ----
    for c in ["director", "country"]:
        df[c] = df[c].where(~df[c].str.lower().isin(PLACEHOLDER_TOKENS), other="Unknown")

    # ---- exact full-row duplicates (audit found 0, kept as a safety net) --
    before = len(df)
    df = df.drop_duplicates()
    dropped_full_dupes = before - len(df)

    # ---- rating class consolidation / pruning (see module docstring) -----
    before = len(df)
    df = df[~df["rating"].isin(DROP_RATING_CLASSES)].copy()
    dropped_rare_classes = before - len(df)
    df["rating"] = df["rating"].replace(RATING_MERGE_MAP)

    # ---- parse date_added, guard against malformed dates -----------------
    df["date_added_parsed"] = pd.to_datetime(df["date_added"], errors="coerce")
    # audit found 0 unparseable dates; if any appear in future data, keep
    # the row (date-derived features degrade gracefully to NaN -> imputed)

    df = df.reset_index(drop=True)

    meta = {
        "dropped_full_duplicates": int(dropped_full_dupes),
        "dropped_rare_rating_rows": int(dropped_rare_classes),
        "rows_after_cleaning": int(len(df)),
    }
    return df, meta


if __name__ == "__main__":
    raw = load_raw()
    cleaned, meta = clean(raw)
    print(meta)
    print(cleaned["rating"].value_counts())
