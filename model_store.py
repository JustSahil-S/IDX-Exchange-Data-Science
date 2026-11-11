"""Persist trained models and their test-set predictions so notebook 06 can evaluate them together."""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DATA_DIR = Path(os.getenv("IDX_DATA_DIR", "data"))
MODELS_DIR = DATA_DIR / "models"
PREDICTIONS_DIR = DATA_DIR / "predictions"


def save_model(name, model, y_true, y_pred, description, dataset):
    """Save `model` to data/models/<name>.joblib and its test predictions (in dollars) to data/predictions/<name>.csv."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, model_path, compress=3)

    pd.DataFrame(
        {
            "model": name,
            "description": description,
            "dataset": dataset,
            "actual": np.asarray(y_true),
            "predicted": np.asarray(y_pred),
        }
    ).to_csv(PREDICTIONS_DIR / f"{name}.csv", index=False)
    print(f"saved {name} -> {model_path}")


def load_model(name):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def load_predictions():
    return pd.concat(
        [pd.read_csv(path) for path in sorted(PREDICTIONS_DIR.glob("*.csv"))],
        ignore_index=True,
    )
