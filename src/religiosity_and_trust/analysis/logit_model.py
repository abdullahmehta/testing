"""Functions to fit a logistic regression model."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper


def fit_logit_model(
    data: pd.DataFrame,
    formula: str,
    subset_cols: list[str],
) -> BinaryResultsWrapper:
    """Fits a logistic regression model using a formula and a subset of columns.

    Args:
        data (pd.DataFrame): The dataset to fit the model on.
        formula (str): The formula for the logistic regression model.
        subset_cols (list[str]): The RHS variables for fitting the model.

    Returns:
        BinaryResultsWrapper: The fitted logistic regression model.

    """
    data_model = data.dropna(subset=subset_cols)
    model = smf.logit(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")
