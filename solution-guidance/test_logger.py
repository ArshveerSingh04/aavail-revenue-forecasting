
import json
import os

import logger


def test_training_log_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_DIR", str(tmp_path))

    logger.update_train_log(
        tag="all",
        dates=("2020-01-01", "2020-01-31"),
        metrics={"rmse": 125.5},
        runtime="000:00:02",
        model_version=0.1,
        model_note="Unit test",
        test=True
    )

    log_file = tmp_path / "test" / "training.jsonl"

    assert log_file.exists()

    with open(log_file, "r", encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert record["event"] == "training"
    assert record["country"] == "all"
    assert record["metrics"]["rmse"] == 125.5
    assert record["model_version"] == 0.1


def test_prediction_log_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_DIR", str(tmp_path))

    logger.update_predict_log(
        country="all",
        y_pred=[150.5],
        y_proba=None,
        target_date="2020-02-01",
        runtime="000:00:01",
        model_version=0.1,
        test=True
    )

    log_file = tmp_path / "test" / "prediction.jsonl"

    assert log_file.exists()

    with open(log_file, "r", encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert record["event"] == "prediction"
    assert record["country"] == "all"
    assert record["prediction"] == [150.5]
    assert record["target_date"] == "2020-02-01"


def test_test_and_production_logs_are_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_DIR", str(tmp_path))

    logger.update_train_log(
        "all",
        ("2020-01-01", "2020-01-31"),
        {"rmse": 100},
        "000:00:01",
        0.1,
        "Production test",
        test=False
    )

    logger.update_train_log(
        "all",
        ("2020-01-01", "2020-01-31"),
        {"rmse": 200},
        "000:00:01",
        0.1,
        "Test environment",
        test=True
    )

    production_file = tmp_path / "production" / "training.jsonl"
    test_file = tmp_path / "test" / "training.jsonl"

    assert production_file.exists()
    assert test_file.exists()

    with open(production_file, "r", encoding="utf-8") as file:
        production_record = json.loads(file.readline())

    with open(test_file, "r", encoding="utf-8") as file:
        test_record = json.loads(file.readline())

    assert production_record["metrics"]["rmse"] == 100
    assert test_record["metrics"]["rmse"] == 200


def test_logs_append_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_DIR", str(tmp_path))

    for value in [100, 200]:
        logger.update_train_log(
            "all",
            ("2020-01-01", "2020-01-31"),
            {"rmse": value},
            "000:00:01",
            0.1,
            "Append test",
            test=True
        )

    log_file = tmp_path / "test" / "training.jsonl"

    with open(log_file, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    assert len(records) == 2
    assert records[0]["metrics"]["rmse"] == 100
    assert records[1]["metrics"]["rmse"] == 200
