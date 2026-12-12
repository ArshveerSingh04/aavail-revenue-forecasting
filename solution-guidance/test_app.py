
import numpy as np
import app as app_module


def setup_client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_home_endpoint():
    client = setup_client()

    response = client.get("/")

    assert response.status_code == 200
    assert "endpoints" in response.get_json()


def test_predict_success(monkeypatch):
    client = setup_client()

    def mock_predict(**kwargs):
        return {
            "y_pred": np.array([150000.0]),
            "y_proba": None
        }

    monkeypatch.setattr(app_module, "model_predict", mock_predict)

    response = client.post(
        "/predict",
        json={
            "country": "all",
            "year": 2019,
            "month": 8,
            "day": 2,
            "test": True
        }
    )

    assert response.status_code == 200
    assert response.get_json()["prediction"] == [150000.0]


def test_predict_missing_fields():
    client = setup_client()

    response = client.post(
        "/predict",
        json={"country": "all"}
    )

    assert response.status_code == 400
    assert "missing_fields" in response.get_json()


def test_predict_invalid_country(monkeypatch):
    client = setup_client()

    def mock_predict(**kwargs):
        raise ValueError("Invalid country")

    monkeypatch.setattr(app_module, "model_predict", mock_predict)

    response = client.post(
        "/predict",
        json={
            "country": "invalid",
            "year": 2019,
            "month": 8,
            "day": 2
        }
    )

    assert response.status_code == 400


def test_train_endpoint(monkeypatch):
    client = setup_client()

    def mock_train(data_dir, test=False):
        return None

    monkeypatch.setattr(app_module, "model_train", mock_train)

    response = client.post(
        "/train",
        json={"test": True}
    )

    assert response.status_code == 200
    assert response.get_json()["test_mode"] is True


def test_logfile_endpoint(monkeypatch):
    client = setup_client()

    def mock_logs(log_type="prediction", test=False, limit=100):
        return [{"country": "all", "prediction": 150000}]

    monkeypatch.setattr(app_module, "read_logs", mock_logs)

    response = client.get("/logfile?type=prediction&test=true")

    assert response.status_code == 200
    assert response.get_json()["count"] == 1


def test_logfile_invalid_type():
    client = setup_client()

    response = client.get("/logfile?type=invalid")

    assert response.status_code == 400
