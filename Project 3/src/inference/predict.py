"""
Production-style inference wrapper.

Loads the saved artifacts ONCE (module-level singletons) and exposes a single
`predict()` function. The API layer imports this module; it never retrains
and never re-implements preprocessing -- it reuses the exact fitted
ColumnTransformer + model saved by src/models/train.py, wrapped around the
same feature-engineering code used at training time (src/features/engineer)
so train/inference preprocessing can never drift apart.
"""
from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.engineer import transform, get_feature_columns

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


class ArtifactError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_artifacts():
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    vocab_path = ARTIFACTS_DIR / "feature_vocab.json"
    meta_path = ARTIFACTS_DIR / "metadata.json"
    if not model_path.exists():
        raise ArtifactError(
            "No trained model found at artifacts/best_model.joblib. "
            "Run `python -m src.models.train` first."
        )
    model = joblib.load(model_path)
    vocab = json.loads(vocab_path.read_text())
    metadata = json.loads(meta_path.read_text())
    return model, vocab, metadata


def predict_one(record: dict) -> dict:
    """record keys: type, country, release_year, duration, listed_in,
    date_added, director (director/country may be 'Unknown')."""
    model, vocab, metadata = load_artifacts()

    required = ["type", "country", "release_year", "duration", "listed_in", "date_added", "director"]
    missing = [k for k in required if k not in record]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    df = pd.DataFrame([record])
    engineered = transform(df, vocab)
    feature_cols = get_feature_columns(vocab)
    X = engineered[feature_cols]

    pred = model.predict(X)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(X)[0]
        classes = model.classes_
        proba = {str(c): float(p) for c, p in sorted(zip(classes, proba_arr), key=lambda x: -x[1])}

    return {
        "predicted_rating": str(pred),
        "probabilities": proba,
        "confidence": float(max(proba.values())) if proba else None,
    }
