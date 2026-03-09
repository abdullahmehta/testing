"""Functions for fitting random forest model."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def fit_random_forest(
    data: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> RandomForestClassifier:
    """Fits a random forest classifier to the data.

    Args:
        data (pd.DataFrame): The dataset to fit the model on.
        outcome (str): The name of the outcome variable.
        predictors (list[str]): The names of the predictor variables.

    Returns:
        RandomForestClassifier: The fitted random forest classifier.

    """
    _fail_if_not_dataframe(data)
    _fail_if_empty_dataframe(data)
    _fail_if_outcome_in_predictors(outcome, predictors)
    _fail_if_cols_not_in_data(data, predictors, outcome)
    _fail_if_all_rows_dropped(data, predictors, outcome)
    _fail_if_predictors_not_numeric(data, predictors)
    data = data[[*predictors, outcome]].dropna().copy()

    x = data[predictors]
    y = data[outcome]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x, y)

    return model


def calculate_feature_importance(model: RandomForestClassifier) -> pd.DataFrame:
    """Calculates the feature importance from a fitted random forest model.

    Args:
        model (RandomForestClassifier): The fitted random forest model.

    Returns:
        pd.DataFrame: A DataFrame containing the features and their importance.

    """
    _fail_if_not_random_forest(model)
    _fail_if_not_fitted(model)
    feature_names = model.feature_names_in_
    importance = model.feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False)
    return importance_df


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


def _fail_if_cols_not_in_data(data, predictors, outcome):
    """Raise KeyError if any predictor or the outcome is missing from data."""
    missing = [col for col in [*predictors, outcome] if col not in data.columns]
    if missing:
        error_msg = f"Columns not found in DataFrame: {missing}"
        raise KeyError(error_msg)


def _fail_if_all_rows_dropped(data, predictors, outcome):
    """Raise ValueError if dropping NaNs removes all rows."""
    if data[[*predictors, outcome]].dropna().empty:
        error_msg = "No rows remain after dropping NaNs."
        raise ValueError(error_msg)


def _fail_if_predictors_not_numeric(data, predictors):
    """Raise TypeError if any predictor column is not numeric."""
    non_numeric = [
        col for col in predictors if not pd.api.types.is_numeric_dtype(data[col])
    ]
    if non_numeric:
        error_msg = f"Predictor columns must be numeric: {non_numeric}"
        raise TypeError(error_msg)


def _fail_if_not_fitted(model):
    """Raise ValueError if the model has not been fitted yet."""
    if not hasattr(model, "feature_names_in_"):
        error_msg = "Model has not been fitted — call fit_random_forest first."
        raise ValueError(error_msg)


def _fail_if_not_random_forest(model):
    """Raise TypeError if model is not a RandomForestClassifier."""
    if not isinstance(model, RandomForestClassifier):
        error_msg = f"Expected a RandomForestClassifier, but got {type(model).__name__}"
        raise TypeError(error_msg)


def _fail_if_outcome_in_predictors(outcome, predictors):
    """Raise ValueError if the outcome variable is also listed as a predictor."""
    if outcome in predictors:
        error_msg = f"Outcome variable '{outcome}' should not be in predictors."
        raise ValueError(error_msg)
