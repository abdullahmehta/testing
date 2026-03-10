"""Tests for regression table functions."""

import numpy as np
import pandas as pd
import pytest

from religiosity_and_trust.analysis.regression_models import fit_ols_model
from religiosity_and_trust.final.make_tables import make_stargazer


@pytest.fixture
def ols_model():
    rng = np.random.default_rng(seed=0)
    x = rng.normal(size=1_000)
    y = 1.0 + 2.0 * x + rng.normal(size=1_000)
    data = pd.DataFrame({"outcome": y, "covariate": x})
    return fit_ols_model(
        data, formula="outcome ~ covariate", subset_cols=["outcome", "covariate"]
    )


def test_make_stargazer_not_regression_result(ols_model) -> None:
    with pytest.raises(TypeError, match=r"Expected a RegressionResultsWrapper"):
        make_stargazer(
            models=[ols_model, "not_a_model"],
            covariate_order=["covariate"],
            covariate_rename={"covariate": "Covariate"},
        )


def test_make_stargazer_show_not_in_models(ols_model) -> None:
    with pytest.raises(
        KeyError, match=r"Variables in 'covariate_order' not found in models"
    ):
        make_stargazer(
            models=[ols_model],
            covariate_order=["nonexistent"],
            covariate_rename={},
        )


def test_make_stargazer_rename_keys_not_in_show(ols_model) -> None:
    with pytest.raises(KeyError, match=r"Rename keys not found in 'covariate_order'"):
        make_stargazer(
            models=[ols_model],
            covariate_order=["covariate"],
            covariate_rename={"nonexistent": "Something"},
        )
