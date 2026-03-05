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
    feature_names = model.feature_names_in_
    importance = model.feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False)
    return importance_df
