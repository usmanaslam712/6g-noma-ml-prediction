"""
Shared code for the model notebooks

- Every notebook imports from here, so all models get exactly the same setup
- That way the comparison is fair: same data, same split, same scoring
- What's in here:
  - loading the data
  - which columns are inputs and which are outputs
  - splitting and rescaling the data
  - the evaluate function (scores and timing)
  - saving and loading each model's best settings
"""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# File locations
# - paths start from the folder this file is in (the repo root)
# - so they work whether a notebook runs from the repo root or from notebooks/
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "noma_dataset.xlsx"
RESULTS_DIR = ROOT / "results"

# Columns
# - inputs: what the model sees (distances, fading, path loss, channel gain)
input_cols = ["User1_Position", "User2_Position",
              "Small_Scale_Fading_User1", "Small_Scale_Fading_User2",
              "Path_Loss_User1", "Path_Loss_User2",
              "Channel_Gain_User1", "Channel_Gain_User2"]
# - outputs: what the model predicts. Power and rate get separate models
power_cols = ["Power_User1", "Power_User2"]
rate_cols = ["Ergodic_Rate_User1", "Ergodic_Rate_User2"]
output_cols = power_cols + rate_cols


def load_data():
    """Read the dataset: 10,000 rows, one scenario per row."""
    return pd.read_excel(DATA_FILE)


def split_and_scale(df):
    """
    Split the rows into 3 groups, then rescale the inputs

    - Train (70%): the model learns from these
    - Validation (15%): used to compare settings and pick the best ones
    - Test (15%): kept aside and used once at the end, for a fair final score
    - random_state=42 means every notebook gets exactly the same rows in each group

    Returns X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, scaler
    """
    X, y = df[input_cols], df[output_cols]
    # - take 15% out for test first
    # - then 17.65% of what's left for validation, which is 15% of all rows
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

    # Rescale
    # - the inputs are on very different scales (distance in metres, path loss in dB)
    # - rescaling puts them all on the same scale, so no input counts more just because its numbers are bigger
    # - the scaler learns only from the training rows, so validation and test stay unseen
    scaler = StandardScaler().fit(X_train)
    return (scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test),
            y_train, y_val, y_test, scaler)


def evaluate(name, model, Xtr, ytr, Xte, yte):
    """
    Train a model, then score it. Same function as in the notebooks

    - MAE: average size of a miss. Lower is better
    - MSE: like MAE, but big misses count much more. Lower is better
    - R2: how much of the change in the real values the model explains. 1 is perfect
    - Train_s: seconds to train. Predict_s: seconds to predict all the given rows
    """
    # time the training
    t0 = time.perf_counter(); model.fit(Xtr, ytr); train_t = time.perf_counter() - t0
    # time the predictions
    t0 = time.perf_counter(); p = model.predict(Xte); pred_t = time.perf_counter() - t0
    return {"Model": name, "MAE": mean_absolute_error(yte, p), "MSE": mean_squared_error(yte, p),
            "R2": r2_score(yte, p), "Train_s": train_t, "Predict_s": pred_t}


def _clean(params):
    # - the grid search sometimes names settings like "estimator__C" instead of just "C"
    # - this cuts off the part before "__", so the settings can go straight into a model, e.g. SVR(**params)
    return {k.split("__")[-1]: v for k, v in params.items()}


def save_best_params(name, power_params, rate_params):
    """
    Save one model's best settings to results/<name>_best_params.json

    - one set for the power model, one for the rate model
    - notebooks 06 and 07 read these, so they don't have to tune again
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}_best_params.json"
    path.write_text(json.dumps({"power": _clean(power_params), "rate": _clean(rate_params)}, indent=2))
    return path


def load_all_best_params():
    """
    Read every saved settings file in results/

    - gives back {model name: {"power": settings, "rate": settings}}
    """
    return {p.name.replace("_best_params.json", ""): json.loads(p.read_text())
            for p in sorted(RESULTS_DIR.glob("*_best_params.json"))}
