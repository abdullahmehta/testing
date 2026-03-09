"""Tests for plotting functions."""

import numpy as np
import pandas as pd
import pytest

from religiosity_and_trust.analysis.regression_models import fit_ols_model
from religiosity_and_trust.final.plot_figures import (
    plot_coef_ci,
    plot_feature_importance,
)


@pytest.fixture
def importance_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": ["x1", "x2", "x3"],
            "importance": [0.5, 0.3, 0.2],
        }
    )


@pytest.fixture
def ols_model():
    rng = np.random.default_rng(seed=0)
    x = rng.normal(size=1_000)
    y = 1.0 + 2.0 * x + rng.normal(size=1_000)
    data = pd.DataFrame({"outcome": y, "covariate": x})
    return fit_ols_model(
        data, formula="outcome ~ covariate", subset_cols=["outcome", "covariate"]
    )


def test_plot_feature_importance_not_dataframe(importance_df: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match=r"Expected a DataFrame"):
        plot_feature_importance(importance_df.to_dict())


def test_plot_feature_importance_empty_dataframe() -> None:
    empty = pd.DataFrame({"feature": [], "importance": []})
    with pytest.raises(ValueError, match=r"DataFrame is empty"):
        plot_feature_importance(empty)


def test_plot_feature_importance_missing_cols() -> None:
    df = pd.DataFrame({"wrong_col": [0.5, 0.3]})
    with pytest.raises(KeyError, match=r"Required columns missing from DataFrame"):
        plot_feature_importance(df)


def test_plot_coef_ci_not_regression_result(ols_model) -> None:
    with pytest.raises(TypeError, match=r"Expected a RegressionResultsWrapper"):
        plot_coef_ci("not_a_model", ols_model, ols_model, var="covariate")


def test_plot_coef_ci_var_not_in_model(ols_model) -> None:
    with pytest.raises(KeyError, match=r"not found in .* parameters"):
        plot_coef_ci(ols_model, ols_model, ols_model, var="nonexistent")
