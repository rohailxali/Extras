# CineVault API — Hugging Face Spaces (Docker SDK)
# Serves the trained model via FastAPI. Does NOT retrain on build — the
# artifacts/ folder (trained pipeline + real metrics) is copied in as-is.

FROM python:3.12-slim

WORKDIR /app

# System deps kept minimal — scikit-learn/pandas wheels don't need a compiler
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the API actually needs at runtime (no data/, no tests/, no
# frontend/ — this Space serves the backend only, per the split-deployment
# setup: frontend on Vercel, API on Hugging Face)
COPY src/ ./src/
COPY api/ ./api/
COPY artifacts/ ./artifacts/

# Hugging Face Spaces (Docker SDK) requires the app to listen on 7860, and
# only /tmp is writable at runtime — this app never writes to disk, so no
# extra config is needed for that.
ENV PORT=7860
EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
