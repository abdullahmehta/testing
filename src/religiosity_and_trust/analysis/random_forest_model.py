import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def fit_random_forest(
    data: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> RandomForestClassifier:
    data = data[[*predictors, outcome]].dropna().copy()

    x = data[predictors]
    y = data[outcome]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x, y)

    return model


def calculate_feature_importance(model: RandomForestClassifier) -> pd.DataFrame:
    feature_names = model.feature_names_in_
    importance = model.feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False)
    return importance_df
