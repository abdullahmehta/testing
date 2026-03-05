"""Functions for fitting OLS models."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper


def fit_ols_model(
    data: pd.DataFrame,
    formula: str,
    subset_cols: list[str],
) -> RegressionResultsWrapper:
    """Fits an OLS regression model using a formula and a subset of columns.

    Args:
        data (pd.DataFrame): The dataset to fit the model on.
        formula (str): The formula for the OLS regression model.
        subset_cols (list[str]): The RHS variables for fitting the model.

    Returns:
        RegressionResultsWrapper: The fitted OLS regression model.

    """
    data_model = data.dropna(subset=subset_cols)
    model = smf.ols(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")
