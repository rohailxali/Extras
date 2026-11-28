#!/usr/bin/env bash
# Trains the model (if artifacts don't already exist) and starts the API.
# Run the frontend separately: cd frontend && python -m http.server 5500
set -e
cd "$(dirname "$0")/.."

if [ ! -f artifacts/best_model.joblib ]; then
  echo "No trained model found — training now..."
  python -m src.models.train
else
  echo "Found existing artifacts/best_model.joblib — skipping retraining."
  echo "(delete the artifacts/ folder if you want to force retraining)"
fi

echo "Starting API on http://127.0.0.1:8000 ..."
uvicorn api.main:app --reload --port 8000
