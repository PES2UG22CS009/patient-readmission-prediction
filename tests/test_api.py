from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_success(monkeypatch):
    # Patch the global model in app.main so tests don't depend on model/model.pkl
    class DummyPipeline:
        def predict_proba(self, X):
            # Return probability for class 1 = 0.8
            return [[0.2, 0.8]]

    import app.main as main_mod

    main_mod._model = DummyPipeline()

    payload = {
        "features": {
            "age": 60,
            "length_of_stay": 5,
            "previous_admissions": 1,
            "medication_count": 3,
        }
    }

    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()

    assert "readmission_prediction" in data
    assert "risk_probability" in data
    assert data["readmission_prediction"] in [0, 1]
    assert 0.0 <= data["risk_probability"] <= 1.0
    assert data["readmission_prediction"] == 1  # because we returned 0.8
