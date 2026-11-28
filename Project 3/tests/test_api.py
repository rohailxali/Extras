"""API tests using FastAPI's TestClient (no real server process needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "type": "TV Show",
    "country": "South Korea",
    "release_year": 2020,
    "duration": "2 Seasons",
    "listed_in": "Crime TV Shows, TV Dramas",
    "date_added": "8/1/2021",
    "director": "Unknown",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_metadata_has_real_class_list():
    r = client.get("/metadata")
    assert r.status_code == 200
    body = r.json()
    assert body["n_classes"] == len(body["final_classes"])
    assert body["n_classes"] > 1


def test_models_endpoint_lists_all_candidates():
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert "random_forest_baseline" in body["models"]
    assert "decision_tree_baseline" in body["models"]
    assert body["selected_model"]


def test_predict_valid_returns_probabilities_summing_to_one():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_rating"]
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6


def test_predict_invalid_type_returns_422():
    bad = dict(VALID_PAYLOAD, type="Documentary")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_invalid_duration_format_returns_422():
    bad = dict(VALID_PAYLOAD, duration="two hours")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_missing_fields_returns_422():
    r = client.post("/predict", json={"type": "Movie"})
    assert r.status_code == 422


def test_predict_out_of_range_year_returns_422():
    bad = dict(VALID_PAYLOAD, release_year=1500)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_malformed_json_returns_422():
    r = client.post(
        "/predict", data="{not valid json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422
