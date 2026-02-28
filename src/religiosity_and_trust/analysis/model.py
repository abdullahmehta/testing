"""Functions for fitting linear regression models with country fixed effects."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from statsmodels.regression.linear_model import RegressionResultsWrapper


def fit_ols_model(
    data: pd.DataFrame,
    formula: str,
) -> RegressionResultsWrapper:
    model = smf.ols(formula, data=data)
    return model.fit(cov_type="HC1")


def fit_logit_model(
    data: pd.DataFrame,
    formula: str,
) -> BinaryResultsWrapper:
    model = smf.logit(formula, data=data)
    return model.fit(cov_type="HC1")


print("hi")
