"""Tests for the FastAPI backend endpoints using httpx ASGITransport."""

import asyncio

import httpx

from api.main import app


def _request(method: str, url: str, **kwargs) -> httpx.Response:
    async def _call() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(_call())


def test_health_endpoint():
    response = _request("GET", "/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert len(data["required_features"]) == 10


def test_predict_endpoint_valid_payload():
    payload = {
        "pressure": 1019.7,
        "maxtemp": 20.3,
        "temparature": 19.3,
        "mintemp": 18.0,
        "dewpoint": 18.4,
        "humidity": 95.0,
        "cloud": 91.0,
        "sunshine": 0.0,
        "winddirection": 40.0,
        "windspeed": 14.2,
    }
    response = _request("POST", "/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in (0, 1)
    assert data["label"] in ("Rainfall", "No Rainfall")
    assert 0.0 <= data["probability_rain"] <= 1.0
    assert abs((data["probability_rain"] + data["probability_no_rain"]) - 1.0) < 1e-2
    assert isinstance(data["top_factors"], list)
    assert len(data["top_factors"]) > 0


def test_predict_endpoint_rejects_invalid_payload():
    bad_payload = {
        "pressure": 1015.0,
        "maxtemp": 15.0,
        "temparature": 14.0,
        "mintemp": 20.0,  # invalid: mintemp > maxtemp
        "dewpoint": 12.0,
        "humidity": 120.0,  # invalid: > 100
        "cloud": 50.0,
        "sunshine": 5.0,
        "winddirection": 90.0,
        "windspeed": 10.0,
    }
    response = _request("POST", "/predict", json=bad_payload)
    assert response.status_code == 422

    missing_payload = {"pressure": 1015.0}
    missing_resp = _request("POST", "/predict", json=missing_payload)
    assert missing_resp.status_code == 422
