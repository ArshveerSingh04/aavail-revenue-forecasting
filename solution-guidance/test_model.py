
import numpy as np
import pandas as pd
import pytest

import model


class DummyModel:
    """A lightweight model for testing predictions."""

    def predict(self, X):
        return np.array([150000.0])


@pytest.fixture
def mock_model_data(monkeypatch):
    """Provide sample data and a dummy model."""

    X = pd.DataFrame({
        "previous_7": [1000],
        "previous_14": [2000],
        "previous_28": [3000],
        "previous_70": [4000],
        "previous_year": [5000],
        "recent_invoices": [100],
        "recent_views": [200]
    })

    all_data = {
        "all": {
            "X": X,
            "y": np.array([150000]),
            "dates": np.array(["2018-01-05"])
        }
    }

    all_models = {
        "all": DummyModel()
    }

    monkeypatch.setattr(
        model,
        "model_load",
        lambda **kwargs: (all_data, all_models)
    )

    monkeypatch.setattr(
        model,
        "update_predict_log",
        lambda *args, **kwargs: None
    )


def test_model_prediction_success(mock_model_data):
    result = model.model_predict(
        country="all",
        year="2018",
        month="01",
        day="05",
        test=True
    )

    assert result["y_pred"][0] == 150000.0
    assert result["y_proba"] is None


def test_model_prediction_invalid_country(mock_model_data):
    with pytest.raises(ValueError, match="could not be found"):
        model.model_predict(
            country="france",
            year="2018",
            month="01",
            day="05",
            test=True
        )


def test_model_prediction_invalid_date_format(mock_model_data):
    with pytest.raises(ValueError, match="Invalid year, month, or day"):
        model.model_predict(
            country="all",
            year="invalid",
            month="01",
            day="05",
            test=True
        )


def test_model_prediction_date_not_available(mock_model_data):
    with pytest.raises(ValueError, match="is not available"):
        model.model_predict(
            country="all",
            year="2018",
            month="01",
            day="06",
            test=True
        )


def test_model_prediction_invalid_calendar_date(mock_model_data):
    with pytest.raises(ValueError, match="Invalid year, month, or day"):
        model.model_predict(
            country="all",
            year="2018",
            month="02",
            day="30",
            test=True
        )
