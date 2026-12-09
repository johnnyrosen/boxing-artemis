"""Load and evaluate the trained GAM and its peak-protection rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "p66_mono_pw.json"
TRAINING_LIMIT_PERCENT = 8
PROTECTED_PEAK = 25


def load_model(path=MODEL_PATH):
    """Load a compatible trained GAM model from JSON."""
    with Path(path).open(encoding="utf-8") as stream:
        model = json.load(stream)
    if model["model_type"] != "mono+pw" or model["limit_pct"] != TRAINING_LIMIT_PERCENT:
        raise ValueError("Unexpected model type or training threshold")
    return model


def prepare(features, model):
    """Apply the original feature transformations and median imputation."""
    x = pd.DataFrame(index=features.index)
    for name in model["features"]:
        if name.startswith("log_"):
            x[name] = np.log(features[name[4:]].clip(lower=1))
        else:
            x[name] = features[name]
            if name in model["clip"]:
                x[name] = x[name].clip(*model["clip"][name])
    # The original experiment fills each test feature with that test set's median.
    x = x.fillna(x.median())
    x = x.fillna(pd.Series(model["training_medians"]))
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Cannot impute one or more model features")
    return x


def predict(features, model):
    """Return scores and removal decisions before and after peak protection."""
    x = prepare(features, model)
    blocks = []
    for name, knot_values in model["knots"].items():
        knots = np.asarray(knot_values, dtype=float)
        blocks.append(
            np.column_stack([np.interp(x[name].to_numpy(), knots, np.eye(len(knots))[i]) for i in range(len(knots))])
        )
    basis = np.column_stack([np.ones(len(x)), *blocks])
    coefficients = np.asarray(model["beta"], dtype=float)
    if basis.shape[1] != len(coefficients):
        raise ValueError("Model coefficient count does not match the feature basis")
    score = basis @ coefficients
    model_removed = score > model["threshold"]
    removed = model_removed & (features["peak"].to_numpy() < PROTECTED_PEAK)
    return score, model_removed, removed
