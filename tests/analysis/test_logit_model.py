"""Tests for the logit model."""

import numpy as np
import pandas as pd
import pytest

from religiosity_and_trust.analysis.regression_models import fit_logit_model

DESIRED_PRECISION: float = 10e-2


@pytest.fixture
def logit_data() -> pd.DataFrame:
    rng = np.random.default_rng(seed=0)
    x = rng.normal(size=100_000)
    coef = 2.0
    prob = 1 / (1 + np.exp(-coef * x))
    return pd.DataFrame(
        {"outcome_numerical": rng.binomial(1, prob), "covariate": x},
    )


def test_fit_logit_model_recover_coefficients(logit_data: pd.DataFrame) -> None:
    formula = "outcome_numerical ~ covariate"
    model = fit_logit_model(
        logit_data, formula=formula, subset_cols=["outcome_numerical", "covariate"]
    )
    params = model.params
    assert np.abs(params["Intercept"]) < DESIRED_PRECISION
    assert np.abs(params["covariate"] - 2.0) < DESIRED_PRECISION


def test_fit_logit_model_not_dataframe(logit_data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a DataFrame"):
        fit_logit_model(
            logit_data.to_dict(), "outcome_numerical ~ covariate", ["covariate"]
        )


def test_fit_logit_model_empty_dataframe() -> None:
    empty = pd.DataFrame({"outcome_numerical": [], "covariate": []})
    with pytest.raises(ValueError, match=r"DataFrame is empty"):
        fit_logit_model(empty, "outcome_numerical ~ covariate", ["covariate"])


def test_fit_logit_model_not_string_formula(logit_data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a string formula"):
        fit_logit_model(logit_data, formula=123, subset_cols=["covariate"])


def test_fit_logit_model_not_list_subset_cols(logit_data: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a list"):
        fit_logit_model(
            logit_data, "outcome_numerical ~ covariate", subset_cols="covariate"
        )


def test_fit_logit_model_cols_not_in_data(logit_data: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match=r"Columns not found in DataFrame"):
        fit_logit_model(
            logit_data, "outcome_numerical ~ covariate", subset_cols=["nonexistent"]
        )


def test_fit_logit_model_all_rows_dropped(logit_data: pd.DataFrame) -> None:
    logit_data["covariate"] = np.nan
    with pytest.raises(ValueError, match=r"No rows remain after dropping NaNs"):
        fit_logit_model(
            logit_data, "outcome_numerical ~ covariate", subset_cols=["covariate"]
        )
