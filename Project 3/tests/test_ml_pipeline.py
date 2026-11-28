"""ML pipeline tests: cleaning, feature engineering, inference."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.clean import load_raw, clean, DROP_RATING_CLASSES, RATING_MERGE_MAP
from src.features.engineer import fit_vocab, transform, get_feature_columns


@pytest.fixture(scope="module")
def cleaned_df():
    raw = load_raw(str(Path(__file__).resolve().parents[1] / "data" / "netflix_titles.csv"))
    cleaned, meta = clean(raw)
    return cleaned, meta


def test_raw_dataset_shape():
    raw = load_raw(str(Path(__file__).resolve().parents[1] / "data" / "netflix_titles.csv"))
    assert raw.shape[0] > 0
    assert set(["type", "country", "release_year", "rating", "duration", "listed_in", "date_added"]).issubset(raw.columns)


def test_cleaning_drops_unmodelable_classes(cleaned_df):
    cleaned, meta = cleaned_df
    assert not set(cleaned["rating"].unique()) & DROP_RATING_CLASSES
    assert "TV-Y7-FV" not in cleaned["rating"].unique()
    assert meta["dropped_rare_rating_rows"] == 6


def test_cleaning_no_placeholder_leaks_through(cleaned_df):
    cleaned, _ = cleaned_df
    assert (cleaned["director"].str.lower() == "not given").sum() == 0
    assert (cleaned["country"].str.lower() == "not given").sum() == 0


def test_cleaning_is_deterministic(cleaned_df):
    cleaned1, _ = cleaned_df
    raw2 = load_raw(str(Path(__file__).resolve().parents[1] / "data" / "netflix_titles.csv"))
    cleaned2, _ = clean(raw2)
    pd.testing.assert_frame_equal(cleaned1.reset_index(drop=True), cleaned2.reset_index(drop=True))


def test_feature_engineering_produces_expected_columns(cleaned_df):
    cleaned, _ = cleaned_df
    vocab = fit_vocab(cleaned)
    engineered = transform(cleaned, vocab)
    feature_cols = get_feature_columns(vocab)
    assert set(feature_cols).issubset(engineered.columns)
    # no NaNs in binary genre flags
    genre_cols = [c for c in feature_cols if c.startswith("genre_")]
    assert engineered[genre_cols].isnull().sum().sum() == 0


def test_feature_engineering_duration_extraction():
    df = pd.DataFrame(
        {
            "type": ["Movie", "TV Show"],
            "country": ["United States", "Unknown"],
            "release_year": [2020, 2019],
            "duration": ["120 min", "3 Seasons"],
            "listed_in": ["Dramas", "Comedies"],
            "date_added": ["1/1/2021", "2/2/2020"],
            "director": ["Unknown", "Unknown"],
        }
    )
    vocab = {"top_genres": ["Dramas", "Comedies"], "top_countries": ["United States"]}
    out = transform(df, vocab)
    assert out.loc[0, "duration_value"] == 120
    assert out.loc[1, "duration_value"] == 3


def test_vocab_fit_only_uses_given_rows_not_global_state():
    small_df = pd.DataFrame(
        {
            "listed_in": ["Dramas, Comedies"] * 50,
            "country": ["United States"] * 50,
        }
    )
    vocab = fit_vocab(small_df)
    assert "Dramas" in vocab["top_genres"]
    assert "United States" in vocab["top_countries"]


def test_predict_one_valid_input():
    from src.inference.predict import predict_one

    result = predict_one(
        {
            "type": "Movie",
            "country": "United States",
            "release_year": 2021,
            "duration": "95 min",
            "listed_in": "Dramas, Thrillers",
            "date_added": "9/1/2021",
            "director": "Unknown",
        }
    )
    assert result["predicted_rating"] in {
        "G", "NR", "PG", "PG-13", "R", "TV-14", "TV-G", "TV-MA", "TV-PG", "TV-Y", "TV-Y7",
    }
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_predict_one_missing_field_raises():
    from src.inference.predict import predict_one

    with pytest.raises(ValueError):
        predict_one({"type": "Movie"})


def test_predict_one_unknown_country_does_not_crash():
    from src.inference.predict import predict_one

    result = predict_one(
        {
            "type": "TV Show",
            "country": "A Country Never Seen In Training",
            "release_year": 2021,
            "duration": "1 Season",
            "listed_in": "Dramas",
            "date_added": "1/1/2021",
            "director": "Unknown",
        }
    )
    assert result["predicted_rating"]
