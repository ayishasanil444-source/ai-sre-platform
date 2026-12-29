
import json

import pytest
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import backend.patchtst_api as patchtst_api


# --------------------------------------------------
# FAKE PATCHTST SERVICE
# --------------------------------------------------

class FakePatchTSTService:

    def predict(self, observations):
        return {
            "machine_id": "machine-1-1",
            "model": "PatchTST",
            "context_length": 64,
            "features": 38,
            "observations_received": len(observations),
            "observations_predicted": len(observations) - 64,
            "anomalies_detected": 0,
            "normal_observations": len(observations) - 64,
            "anomaly_threshold": 1.6476647377014162,
            "device": "cpu",
            "predictions": []
        }


# --------------------------------------------------
# TEST APPLICATION
# --------------------------------------------------

app = FastAPI()

app.include_router(patchtst_api.router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    errors = []

    for error in exc.errors():
        errors.append({
            "type": error.get("type", "validation_error"),
            "loc": list(error.get("loc", [])),
            "msg": error.get("msg", "Invalid input")
        })

    return JSONResponse(
        status_code=422,
        content={"detail": errors}
    )


client = TestClient(app)


# --------------------------------------------------
# TEST FIXTURE
# --------------------------------------------------

@pytest.fixture(autouse=True)
def mock_patchtst_service(monkeypatch):

    monkeypatch.setattr(
        patchtst_api,
        "get_patchtst_service",
        lambda: FakePatchTSTService()
    )


# --------------------------------------------------
# SAMPLE DATA
# --------------------------------------------------

def create_valid_features(rows=65, columns=38):

    return [
        [0.1 for _ in range(columns)]
        for _ in range(rows)
    ]


# --------------------------------------------------
# TEST 1: SUCCESSFUL PREDICTION
# --------------------------------------------------

def test_patchtst_prediction_success():

    payload = {
        "machine_id": "machine-1-1",
        "features": create_valid_features()
    }

    response = client.post(
        "/predict-smd-patchtst",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["machine_id"] == "machine-1-1"
    assert result["model"] == "PatchTST"
    assert result["observations_received"] == 65
    assert result["observations_predicted"] == 1
    assert result["anomaly_threshold"] > 0


# --------------------------------------------------
# TEST 2: UNSUPPORTED MACHINE
# --------------------------------------------------

def test_patchtst_unsupported_machine():

    payload = {
        "machine_id": "machine-2-1",
        "features": create_valid_features()
    }

    response = client.post(
        "/predict-smd-patchtst",
        json=payload
    )

    assert response.status_code == 422


# --------------------------------------------------
# TEST 3: INSUFFICIENT OBSERVATIONS
# --------------------------------------------------

def test_patchtst_insufficient_observations():

    payload = {
        "machine_id": "machine-1-1",
        "features": create_valid_features(rows=50)
    }

    response = client.post(
        "/predict-smd-patchtst",
        json=payload
    )

    assert response.status_code == 422


# --------------------------------------------------
# TEST 4: INCORRECT FEATURE COUNT
# --------------------------------------------------

def test_patchtst_incorrect_feature_count():

    payload = {
        "machine_id": "machine-1-1",
        "features": create_valid_features(columns=30)
    }

    response = client.post(
        "/predict-smd-patchtst",
        json=payload
    )

    assert response.status_code == 422


# --------------------------------------------------
# TEST 5: NAN VALIDATION
# --------------------------------------------------

def test_patchtst_nan_values():

    features = create_valid_features()
    features[0][0] = float("nan")

    payload = {
        "machine_id": "machine-1-1",
        "features": features
    }

    raw_json = json.dumps(payload, allow_nan=True)

    response = client.post(
        "/predict-smd-patchtst",
        content=raw_json,
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
