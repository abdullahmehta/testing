"""Functions for fitting linear regression models with country fixed effects."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper


def fit_ols_model(
    data: pd.DataFrame,
    formula: str,
    subset_cols: list[str],
) -> RegressionResultsWrapper:
    data_model = data.dropna(subset=subset_cols)
    model = smf.ols(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")
