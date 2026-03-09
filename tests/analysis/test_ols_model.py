"""Tests for the OLS model."""

import numpy as np
import pandas as pd
import pytest

from religiosity_and_trust.analysis.regression_models import fit_ols_model

DESIRED_PRECISION: float = 10e-2


@pytest.fixture
def ols_data() -> pd.DataFrame:
    rng = np.random.default_rng(seed=0)
    x = rng.normal(size=100_000)
    true_intercept = 1.0
    true_coef = 3.0
    noise = rng.normal(scale=1.0, size=100_000)
    y = true_intercept + true_coef * x + noise
    return pd.DataFrame({"outcome": y, "covariate": x})


def test_fit_ols_model_recover_coefficients(ols_data: pd.DataFrame) -> None:
    formula = "outcome ~ covariate"
    model = fit_ols_model(
        ols_data, formula=formula, subset_cols=["outcome", "covariate"]
    )
    params = model.params
    assert np.abs(params["Intercept"] - 1.0) < DESIRED_PRECISION
    assert np.abs(params["covariate"] - 3.0) < DESIRED_PRECISION


def test_fit_ols_model_empty_dataframe() -> None:
    empty = pd.DataFrame({"outcome": [], "covariate": []})
    with pytest.raises(ValueError, match=r"DataFrame is empty"):
        fit_ols_model(empty, "outcome ~ covariate", ["covariate"])


def test_fit_ols_model_not_string_formula(ols_data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a string formula"):
        fit_ols_model(ols_data, formula=123, subset_cols=["covariate"])


def test_fit_ols_model_not_list_subset_cols(ols_data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a list"):
        fit_ols_model(ols_data, "outcome ~ covariate", subset_cols="covariate")


def test_fit_ols_model_cols_not_in_data(ols_data: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match=r"Columns not found in DataFrame"):
        fit_ols_model(ols_data, "outcome ~ covariate", subset_cols=["nonexistent"])


def test_fit_ols_model_all_rows_dropped(ols_data: pd.DataFrame) -> None:
    ols_data["covariate"] = np.nan
    with pytest.raises(ValueError, match=r"No rows remain after dropping NaNs"):
        fit_ols_model(ols_data, "outcome ~ covariate", subset_cols=["covariate"])
