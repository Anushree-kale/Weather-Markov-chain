"""Endpoint + matrix-math checks. Run: python backend/tests/test_api.py (or pytest)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app  # noqa: E402
from weather_markov import K, STATES  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["records"] > 0


def test_matrix_rows_sum_to_one():
    for order in (1, 2, 3):
        m = np.array(client.get(f"/api/model/Mumbai?season=Monsoon&order={order}").json()["matrix"])
        assert m.shape == (K ** order, K)
        assert np.allclose(m.sum(1), 1.0), m.sum(1)
        assert (m >= 0).all()


def test_steady_state_is_a_fixed_point():
    """pi @ P == pi for the order-1 chain."""
    P = np.array(client.get("/api/model/Delhi?order=1").json()["matrix"])
    pi = np.array(list(client.get("/api/model/Delhi/steady-state").json()["distribution"].values()))
    assert abs(pi.sum() - 1) < 1e-3
    assert np.abs(pi @ P - pi).max() < 1e-3, pi @ P - pi


def test_forecast_shape_and_normalisation():
    r = client.get("/api/predict/Chennai/forecast?days=5&paths=2000").json()
    assert len(r["daily"]) == 5
    for day in r["daily"]:
        assert abs(sum(day["probabilities"].values()) - 1) < 1e-3
        assert day["state"] in STATES
    assert 0 <= r["simulation"]["any_rain"] <= 1


def test_simulation_agrees_with_exact_forecast():
    r = client.get("/api/predict/Kolkata/forecast?days=1&paths=40000").json()
    assert abs(r["simulation"]["dry_tomorrow"]
               - (r["daily"][0]["probabilities"]["Sunny"]
                  + r["daily"][0]["probabilities"]["Cloudy"])) < 0.02


def test_custom_history_sets_the_order():
    r = client.post("/api/predict/custom",
                    json={"history": ["Sunny", "Rainy"], "location": "Pune", "days": 3}).json()
    assert r["history"] == ["Sunny", "Rainy"] and len(r["daily"]) == 3


def test_eval_beats_climatology():
    c = client.get("/api/eval/Delhi/compare").json()
    by = {m["model"]: m for m in c["models"]}
    assert by["markov-o1"]["logloss"] < by["climatology"]["logloss"]
    a = client.get("/api/eval/Delhi/accuracy").json()
    assert 0 < a["accuracy"] < 1 and set(a["per_class"]) == set(STATES)


def test_confusion_counts_match_test_size():
    cm = client.get("/api/eval/Delhi/confusion-matrix").json()
    n = client.get("/api/eval/Delhi/accuracy").json()["n_test"]
    assert sum(map(sum, cm["counts"])) == n


def test_data_paging_and_states():
    r = client.get("/api/data/Jaipur?limit=5&offset=10").json()
    assert len(r["records"]) == 5 and r["total"] > 100
    assert r["records"][0]["state"] in STATES
    assert len(client.get("/api/data/Jaipur/states?limit=30").json()["states"]) == 30


def test_train_and_delete_roundtrip():
    a = client.post("/api/model/train", json={"location": "Pune", "season": "Winter",
                                              "order": 2}).json()
    assert a["level"] == "city+season" and a["support"] > 0
    assert any(m["id"] == a["id"] for m in client.get("/api/model").json()["models"])
    assert client.delete("/api/model/Pune?season=Winter&order=2").json()["deleted"] >= 1


def test_errors_have_one_shape():
    for url in ("/api/predict/Atlantis/next", "/api/model/Atlantis"):
        r = client.get(url)
        assert r.status_code == 404 and set(r.json()["error"]) == {"status", "detail", "path"}
    bad = client.get("/api/predict/Delhi/forecast?days=999")
    assert bad.status_code == 422 and bad.json()["error"]["status"] == 422
    assert client.get("/api/predict/Delhi/next?season=Nope").status_code == 422


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} checks passed")
