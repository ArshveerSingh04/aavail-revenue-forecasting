
from flask import Flask, request, jsonify
from model import model_train, model_predict
from logger import read_logs
import os

app = Flask(__name__)

# Project data directories
TRAIN_DATA_DIR = os.path.join("..", "cs-train")
PRODUCTION_DATA_DIR = os.path.join("..", "cs-production")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "AI Workflow Capstone API is running",
        "endpoints": ["/train", "/predict", "/logfile"]
    })


@app.route("/train", methods=["POST"])
def train():
    try:
        data = request.get_json(silent=True) or {}
        test_mode = data.get("test", False)
        data_dir = TRAIN_DATA_DIR
        if not os.path.isdir(data_dir):
            return jsonify({"error": "Training data directory not found"}), 400

        model_train(data_dir, test=test_mode)

        return jsonify({
            "message": "Model training completed successfully",
            "test_mode": test_mode
        }), 200

    except Exception as exc:
        app.logger.exception("Training failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "A JSON request body is required"}), 400

    required_fields = ["country", "year", "month", "day"]
    missing_fields = [field for field in required_fields if field not in data]

    if missing_fields:
        return jsonify({
            "error": "Missing required fields",
            "missing_fields": missing_fields
        }), 400

    try:
        result = model_predict(
            country=data["country"],
            year=data["year"],
            month=data["month"],
            day=data["day"],
            test=data.get("test", False),
            data_dir=TRAIN_DATA_DIR if data.get("test", False)
            else PRODUCTION_DATA_DIR
        )

        return jsonify({
            "country": data["country"],
            "prediction": result["y_pred"].tolist(),
            "probability": result["y_proba"]
        }), 200

    except (ValueError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/logfile", methods=["GET"])
def logfile():
    log_type = request.args.get("type", "prediction")
    test_mode = request.args.get("test", "false").lower() == "true"

    if log_type not in ["training", "prediction"]:
        return jsonify({
            "error": "Invalid log type. Use 'training' or 'prediction'."
        }), 400

    try:
        logs = read_logs(log_type=log_type, test=test_mode)

        return jsonify({
            "log_type": log_type,
            "test_mode": test_mode,
            "count": len(logs),
            "logs": logs
        }), 200

    except Exception as exc:
        app.logger.exception("Could not retrieve logs")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
