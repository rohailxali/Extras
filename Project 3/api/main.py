"""
CineVault API -- FastAPI backend.

Run: uvicorn api.main:app --reload --port 8000   (from project root)

Loads the trained model ONCE at startup (module import time, via
src.inference.predict.load_artifacts' lru_cache). Never retrains on
request. All numbers returned come from the real saved artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.predict import predict_one, load_artifacts, ArtifactError

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"

app = FastAPI(
    title="CineVault Audience Rating Intelligence API",
    description="Predicts the audience rating category of Netflix-style content from its metadata.",
    version="1.0.0",
)

# Locked down to a specific frontend origin via the ALLOWED_ORIGIN env var
# once you know your deployed frontend URL (e.g. Vercel). Defaults to "*"
# (any origin) for local development.
allowed_origin = os.environ.get("ALLOWED_ORIGIN", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origin],
    allow_methods=["*"],
    allow_headers=["*"],
)

VALID_TYPES = {"Movie", "TV Show"}


class PredictRequest(BaseModel):
    type: str = Field(..., description="'Movie' or 'TV Show'")
    country: str = Field(..., description="Primary country of production, or 'Unknown'")
    release_year: int = Field(..., ge=1900, le=2035)
    duration: str = Field(..., description="e.g. '95 min' for movies, '2 Seasons' for TV shows")
    listed_in: str = Field(..., description="Comma-separated genres, e.g. 'Dramas, Thrillers'")
    date_added: str = Field(..., description="M/D/YYYY, the date the title was added to the catalog")
    director: Optional[str] = Field("Unknown", description="Director name, or 'Unknown'")

    @field_validator("type")
    @classmethod
    def validate_type(cls, v):
        if v not in VALID_TYPES:
            raise ValueError(f"type must be one of {VALID_TYPES}")
        return v

    @field_validator("duration")
    @classmethod
    def validate_duration(cls, v):
        import re

        if not re.match(r"^\d+\s+(min|Season|Seasons)$", v.strip()):
            raise ValueError("duration must look like '95 min' or '2 Seasons'")
        return v


class PredictResponse(BaseModel):
    predicted_rating: str
    confidence: Optional[float]
    probabilities: Optional[dict]


@app.get("/api/health")
def health():
    try:
        load_artifacts()
        model_ready = True
    except ArtifactError:
        model_ready = False
    return {"status": "ok", "model_loaded": model_ready}


@app.get("/api/metadata")
def metadata():
    try:
        _, _, meta = load_artifacts()
    except ArtifactError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return meta


@app.get("/api/metrics")
def metrics():
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="metrics.json not found; run training first.")
    return json.loads(path.read_text())


@app.get("/api/models")
def models():
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="metrics.json not found; run training first.")
    m = json.loads(path.read_text())
    summary = {}
    for k, v in m.items():
        if isinstance(v, dict) and "accuracy" in v:
            summary[k] = {
                "accuracy": v["accuracy"],
                "f1_weighted": v["f1_weighted"],
                "f1_macro": v["f1_macro"],
                "precision_macro": v["precision_macro"],
                "recall_macro": v["recall_macro"],
            }
    return {"models": summary, "selected_model": m.get("selected_model")}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        result = predict_one(req.model_dump())
    except ArtifactError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed. Please check your input values.")
    return result
