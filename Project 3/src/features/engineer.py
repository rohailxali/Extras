"""
Feature engineering for CineVault.

Every feature here is derived ONLY from columns that actually exist in the
uploaded dataset (type, director, country, date_added, release_year,
duration, listed_in). No assumed columns (cast, description, etc.).

Target (`rating`) is NEVER used to derive a feature -> no leakage.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

CURRENT_YEAR_FALLBACK = 2021  # dataset's own max release_year / date_added year

# Genres with fewer than this many occurrences get folded into "Other" to
# control cardinality (listed_in has 513 unique multi-genre combinations).
MIN_GENRE_COUNT = 40
# Countries with fewer than this many occurrences get folded into "Other".
MIN_COUNTRY_COUNT = 20

TOP_GENRES: list[str] | None = None  # learned from TRAIN split only, set via fit_genre_vocab
TOP_COUNTRIES: list[str] | None = None


def fit_vocab(train_df: pd.DataFrame):
    """Learn genre / country vocabularies from the TRAINING split ONLY,
    to avoid any test-set leakage into feature engineering."""
    genre_series = (
        train_df["listed_in"].astype(str).str.split(",").explode().str.strip()
    )
    genre_counts = genre_series.value_counts()
    top_genres = genre_counts[genre_counts >= MIN_GENRE_COUNT].index.tolist()

    country_counts = train_df["country"].value_counts()
    top_countries = country_counts[country_counts >= MIN_COUNTRY_COUNT].index.tolist()

    return {"top_genres": top_genres, "top_countries": top_countries}


def transform(df: pd.DataFrame, vocab: dict) -> pd.DataFrame:
    df = df.copy()

    # duration: numeric value + implicit unit (unit == type, so unit itself
    # is redundant with `type` and not encoded separately)
    df["duration_value"] = df["duration"].str.extract(r"(\d+)").astype(float)

    # temporal features
    df["date_added_parsed"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["added_year"] = df["date_added_parsed"].dt.year
    df["added_month"] = df["date_added_parsed"].dt.month
    # content age at the moment it was added to the catalog (clipped at 0 --
    # 14 rows in the audit had added_year < release_year, a minor upstream
    # data-entry inconsistency; clipping avoids nonsensical negative ages
    # rather than dropping otherwise-valid rows)
    df["catalog_age_at_add"] = (df["added_year"] - df["release_year"]).clip(lower=0)
    df["content_age_years"] = (CURRENT_YEAR_FALLBACK - df["release_year"]).clip(lower=0)

    # genre-derived features
    df["num_genres"] = df["listed_in"].astype(str).str.split(",").apply(len)
    for g in vocab["top_genres"]:
        col = "genre_" + "".join(ch if ch.isalnum() else "_" for ch in g).strip("_")
        df[col] = df["listed_in"].astype(str).apply(
            lambda s, g=g: 1 if g in [x.strip() for x in s.split(",")] else 0
        )

    # director / country signal quality
    df["director_known"] = (df["director"] != "Unknown").astype(int)
    df["country_known"] = (df["country"] != "Unknown").astype(int)
    df["country_grouped"] = np.where(
        df["country"].isin(vocab["top_countries"]), df["country"], "Other"
    )

    return df


NUMERIC_FEATURES = [
    "release_year",
    "duration_value",
    "num_genres",
    "content_age_years",
    "catalog_age_at_add",
    "added_month",
    "director_known",
    "country_known",
]
CATEGORICAL_FEATURES = ["type", "country_grouped"]
# genre_* binary columns are added dynamically based on the fitted vocab


def get_genre_columns(vocab: dict) -> list[str]:
    return [
        "genre_" + "".join(ch if ch.isalnum() else "_" for ch in g).strip("_")
        for g in vocab["top_genres"]
    ]


def get_feature_columns(vocab: dict) -> list[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES + get_genre_columns(vocab)
