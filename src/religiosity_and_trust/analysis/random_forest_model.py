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

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(x, y)

    return model
