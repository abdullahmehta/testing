"""Tests for the OLS model."""

import numpy as np
import pandas as pd
import pytest

from religiosity_and_trust.analysis.random_forest_model import (
    fit_random_forest,
)


@pytest.fixture
def rf_data() -> pd.DataFrame:
    rng = np.random.default_rng(seed=0)
    x1 = rng.normal(size=10_000)
    x2 = rng.normal(size=10_000)
    noise = rng.normal(scale=0.1, size=10_000)
    y = 2.0 * x1 + noise
    return pd.DataFrame({"outcome": (y > 0).astype(int), "x1": x1, "x2": x2})


def test_rf_model_output_shape(rf_data: pd.DataFrame) -> None:
    model = fit_random_forest(rf_data, outcome="outcome", predictors=["x1", "x2"])
    predictions = model.predict(rf_data[["x1", "x2"]])
    assert predictions.shape == (len(rf_data),)


def test_rf_model_predictions_finite(rf_data: pd.DataFrame) -> None:
    model = fit_random_forest(rf_data, outcome="outcome", predictors=["x1", "x2"])
    predictions = model.predict(rf_data[["x1", "x2"]])
    assert np.all(np.isfinite(predictions))


def test_rf_model_better_than_baseline(rf_data):
    model = fit_random_forest(rf_data, outcome="outcome", predictors=["x1", "x2"])
    predictions = model.predict(rf_data[["x1", "x2"]])
    rf_mse = np.mean((predictions - rf_data["outcome"]) ** 2)
    baseline_mse = np.mean((rf_data["outcome"].mean() - rf_data["outcome"]) ** 2)
    assert rf_mse < baseline_mse
