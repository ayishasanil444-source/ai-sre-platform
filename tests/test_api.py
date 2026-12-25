
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from fastapi.testclient import TestClient

from backend.main import app
from backend.database import Base, get_db


# ==========================================
# 1. CREATE TEMPORARY TEST DATABASE
# ==========================================

SQLALCHEMY_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine
)


# ==========================================
# 2. CREATE TEST DATABASE TABLES
# ==========================================

Base.metadata.create_all(bind=test_engine)


# ==========================================
# 3. OVERRIDE DATABASE DEPENDENCY
# ==========================================

def override_get_db():

    db = TestingSessionLocal()

    try:
        yield db

    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


# ==========================================
# 4. CREATE TEST CLIENT
# ==========================================

client = TestClient(app)


# ==========================================
# 5. RESET TEST DATABASE BEFORE EACH TEST
# ==========================================

@pytest.fixture(autouse=True)
def reset_database():

    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    yield

    Base.metadata.drop_all(bind=test_engine)


# ==========================================
# TEST 1: HOME ENDPOINT
# ==========================================

def test_home():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "Running"


# ==========================================
# TEST 2: HEALTH CHECK
# ==========================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


# ==========================================
# TEST 3: INVALID FEATURE COUNT
# ==========================================

def test_invalid_feature_count():

    response = client.post(
        "/predict",
        json={"features": [0.1, 0.2, 0.3]}
    )

    assert response.status_code == 422


# ==========================================
# TEST 4: NORMAL PREDICTION
# ==========================================

def test_normal_prediction():

    features = [
        0.075269, 0.065678, 0.070234, 0.074332,
        0.933333, 0.274011, 0.031081, 0.0,
        0.134132, 0.081081, 0.027397, 0.067808,
        0.125842, 0.150751, 0.121988, 0.091978,
        0.09396, 0.074155, 0.935405, 0.018077,
        0.03201, 0.016584, 0.077702, 0.008596,
        0.068036, 0.048893, 0.000386, 0.000034,
        0.064432, 0.0645
    ]

    response = client.post(
        "/predict",
        json={"features": features}
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "Normal"
    assert response.json()["incident"] is None


# ==========================================
# TEST 5: INCIDENT HISTORY
# ==========================================

def test_get_incidents():

    response = client.get("/incidents")

    assert response.status_code == 200
    assert isinstance(response.json(), list)
    assert response.json() == []


# ==========================================
# TEST 6: ANOMALY PREDICTION
# ==========================================

def test_anomaly_prediction():

    features = [
        0.150538, 0.105932, 0.081382, 0.074332,
        0.928205, 0.274953, 0.03321, 0.000122,
        0.138756, 0.108108, 0.041096, 0.075785,
        0.127824, 0.150751, 0.161648, 0.134971,
        0.179179, 0.146421, 0.999928, 0.019487,
        0.079412, 0.018028, 0.148962, 0.017192,
        0.134487, 0.130726, 0.000386, 0.000034,
        0.12452, 0.124584
    ]

    response = client.post(
        "/predict",
        json={"features": features}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "Anomaly"
    assert result["incident"] is not None
    assert result["incident"]["status"] == "open"
    assert result["incident"]["severity"] in [
        "low", "medium", "high", "critical"
    ]


# ==========================================
# TEST 7: INCIDENT STATUS UPDATE
# ==========================================

def test_update_incident_status():

    features = [
        0.150538, 0.105932, 0.081382, 0.074332,
        0.928205, 0.274953, 0.03321, 0.000122,
        0.138756, 0.108108, 0.041096, 0.075785,
        0.127824, 0.150751, 0.161648, 0.134971,
        0.179179, 0.146421, 0.999928, 0.019487,
        0.079412, 0.018028, 0.148962, 0.017192,
        0.134487, 0.130726, 0.000386, 0.000034,
        0.12452, 0.124584
    ]

    prediction_response = client.post(
        "/predict",
        json={"features": features}
    )

    incident_id = prediction_response.json()["incident"]["incident_id"]

    incidents_response = client.get("/incidents")

    database_id = incidents_response.json()[0]["id"]

    response = client.patch(
        f"/incidents/{database_id}/status",
        json={"status": "investigating"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "investigating"
    assert response.json()["incident_id"] == incident_id


# ==========================================
# TEST 8: INVALID INCIDENT STATUS
# ==========================================

def test_invalid_incident_status():

    response = client.patch(
        "/incidents/1/status",
        json={"status": "unknown"}
    )

    assert response.status_code == 422


# ==========================================
# TEST 9: NONEXISTENT INCIDENT
# ==========================================

def test_nonexistent_incident():

    response = client.get("/incidents/99999")

    assert response.status_code == 404


# ==========================================
# TEST 10: NONEXISTENT INCIDENT STATUS UPDATE
# ==========================================

def test_update_nonexistent_incident():

    response = client.patch(
        "/incidents/99999/status",
        json={"status": "resolved"}
    )

    assert response.status_code == 404
