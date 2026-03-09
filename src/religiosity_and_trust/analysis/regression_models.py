"""Functions to fit a logistic regression model."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from statsmodels.regression.linear_model import RegressionResultsWrapper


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
    _fail_if_not_dataframe(data)
    _fail_if_empty_dataframe(data)
    _fail_if_not_string(formula)
    _fail_if_not_list(subset_cols)
    _fail_if_cols_not_in_data(data, subset_cols)
    _fail_if_all_rows_dropped(data, subset_cols)

    data_model = data.dropna(subset=subset_cols)
    model = smf.logit(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")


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
    _fail_if_not_dataframe(data)
    _fail_if_empty_dataframe(data)
    _fail_if_not_string(formula)
    _fail_if_not_list(subset_cols)
    _fail_if_cols_not_in_data(data, subset_cols)
    _fail_if_all_rows_dropped(data, subset_cols)

    data_model = data.dropna(subset=subset_cols)
    model = smf.ols(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")


# Error handling


def _fail_if_not_dataframe(data):
    """Raise TypeError if data is not a pandas DataFrame."""
    if not isinstance(data, pd.DataFrame):
        error_msg = f"Expected a DataFrame, but got {type(data).__name__}"
        raise TypeError(error_msg)


def _fail_if_empty_dataframe(data):
    """Raise ValueError if the DataFrame has no rows."""
    if data.empty:
        error_msg = "DataFrame is empty — no rows to fit the model on."
        raise ValueError(error_msg)


def _fail_if_not_string(formula):
    """Raise TypeError if formula is not a string."""
    if not isinstance(formula, str):
        error_msg = f"Expected a string formula, but got {type(formula).__name__}"
        raise TypeError(error_msg)


def _fail_if_not_list(subset_cols):
    """Raise TypeError if subset_cols is not a list."""
    if not isinstance(subset_cols, list):
        error_msg = f"Expected a list, but got {type(subset_cols).__name__}"
        raise TypeError(error_msg)


def _fail_if_cols_not_in_data(data, subset_cols):
    """Raise KeyError if any column in subset_cols is missing from data."""
    missing = [col for col in subset_cols if col not in data.columns]
    if missing:
        error_msg = f"Columns not found in DataFrame: {missing}"
        raise KeyError(error_msg)


def _fail_if_all_rows_dropped(data, subset_cols):
    """Raise ValueError if dropping NaNs in subset_cols removes all rows."""
    if data.dropna(subset=subset_cols).empty:
        error_msg = "No rows remain after dropping NaNs in subset_cols."
        raise ValueError(error_msg)
