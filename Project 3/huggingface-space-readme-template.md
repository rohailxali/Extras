---
title: CineVault API
emoji: 🎬
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
---

# CineVault Audience Rating Intelligence — API

FastAPI backend serving a trained Random Forest classifier that predicts
Netflix-style audience rating categories (G, PG, PG-13, R, TV-Y, TV-Y7,
TV-G, TV-PG, TV-14, TV-MA, NR) from title metadata.

- `GET /health` — model load status
- `GET /metadata` — dataset + feature info
- `GET /metrics` — full evaluation results for all trained candidates
- `GET /models` — model comparison summary
- `POST /predict` — predict a rating from title metadata

Full project (training pipeline, dataset forensics, frontend) is on GitHub:
<add your GitHub repo link here>
