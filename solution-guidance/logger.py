
import os
import json
import threading
from datetime import datetime, timezone

# Keep logs separate from the model and application code
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.getenv("LOG_DIR", os.path.join(BASE_DIR, "logs"))

LOCK = threading.Lock()


def _get_log_file(log_type, test=False):
    """Return the appropriate production or test log file."""

    environment = "test" if test else "production"

    directory = os.path.join(LOG_DIR, environment)
    os.makedirs(directory, exist_ok=True)

    return os.path.join(directory, f"{log_type}.jsonl")


def _json_safe(value):
    """Convert NumPy and other non-standard values into JSON-safe values."""

    if hasattr(value, "tolist"):
        return value.tolist()

    if hasattr(value, "item"):
        return value.item()

    return str(value)


def _write_log(log_type, entry, test=False):
    """Write one log entry as a JSON line."""

    log_file = _get_log_file(log_type, test)

    with LOCK:
        with open(log_file, "a", encoding="utf-8") as file:
            file.write(
                json.dumps(entry, default=_json_safe) + "\n"
            )

    return log_file


def update_train_log(tag, dates, metrics, runtime,
                     model_version, model_note, test=False):
    """Record model training information."""

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "training",
        "country": tag,
        "training_dates": dates,
        "metrics": metrics,
        "runtime": runtime,
        "model_version": model_version,
        "model_note": model_note
    }

    return _write_log("training", entry, test)


def update_predict_log(country, y_pred, y_proba, target_date,
                       runtime, model_version, test=False):
    """Record model prediction information."""

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "prediction",
        "country": country,
        "prediction": y_pred,
        "probability": y_proba,
        "target_date": target_date,
        "runtime": runtime,
        "model_version": model_version
    }

    return _write_log("prediction", entry, test)


def read_logs(log_type="prediction", test=False, limit=100):
    """Read the most recent log entries."""

    if log_type not in ("prediction", "training"):
        raise ValueError("Invalid log type")

    if limit < 1:
        raise ValueError("Limit must be positive")

    log_file = _get_log_file(log_type, test)

    if not os.path.exists(log_file):
        return []

    with LOCK:
        with open(log_file, "r", encoding="utf-8") as file:
            entries = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    return entries[-limit:]
