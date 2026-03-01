import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def fit_random_forest(
    data: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> RandomForestClassifier:
    data = data[predictors + [outcome]].dropna().copy()
    
    for col in data.select_dtypes(include="category").columns:
        data[col] = data[col].cat.codes
    
    X = data[predictors]
    y = data[outcome]
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    importances = pd.Series(model.feature_importances_, index=predictors)
    print(importances.sort_values(ascending=False))
    
    return model