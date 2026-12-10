import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_project_artifacts():
    with (ROOT / "models" / "best_model.pkl").open("rb") as f:
        model = pickle.load(f)
    with (ROOT / "models" / "scaler.pkl").open("rb") as f:
        scaler = pickle.load(f)
    metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text())
    return model, scaler, metadata


def test_required_files_exist():
    required = [
        ROOT / "Dataset" / "processed_data.pkl",
        ROOT / "Dataset" / "predictions.csv",
        ROOT / "models" / "best_model.pkl",
        ROOT / "models" / "scaler.pkl",
        ROOT / "models" / "model_metadata.json",
        ROOT / "app" / "app.py",
    ]
    assert all(path.is_file() for path in required)


def test_prediction_artifacts_are_consistent():
    model, scaler, _ = load_project_artifacts()
    with (ROOT / "Dataset" / "processed_data.pkl").open("rb") as f:
        data = pickle.load(f)
    predictions = pd.read_csv(ROOT / "Dataset" / "predictions.csv")
    assert list(data["X_test_raw"].columns) == FEATURES
    assert len(predictions) == len(data["y_test"])
    scaled = scaler.transform(data["X_test_raw"])
    reproduced = model.predict(pd.DataFrame(scaled, columns=FEATURES))
    assert np.allclose(reproduced, predictions["RandomForest"].to_numpy(), atol=1e-8)


def test_metadata_has_valid_thresholds():
    _, _, metadata = load_project_artifacts()
    thresholds = metadata["price_category_thresholds"]
    assert thresholds["low_upper"] < thresholds["medium_upper"]
    assert metadata["target"] == "MedHouseVal"
    assert metadata["features"] == FEATURES


def test_model_accepts_one_valid_row():
    model, scaler, _ = load_project_artifacts()
    row = pd.DataFrame([[3.87, 28, 5.4, 1.1, 1425, 3.0, 34.05, -118.24]], columns=FEATURES)
    result = model.predict(pd.DataFrame(scaler.transform(row), columns=FEATURES))
    assert len(result) == 1
    assert np.isfinite(result[0])
