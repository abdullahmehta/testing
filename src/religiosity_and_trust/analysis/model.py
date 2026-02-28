"""Functions for fitting linear regression models with country fixed effects."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from statsmodels.regression.linear_model import RegressionResultsWrapper
from sklearn.ensemble import RandomForestClassifier

def fit_ols_model(data: pd.DataFrame, formula: str) -> RegressionResultsWrapper:
    data = data.dropna()
    model = smf.ols(formula, data=data, missing="drop")
    return model.fit(cov_type="HC1")


def fit_logit_model(
    data: pd.DataFrame,
    formula: str,
) -> BinaryResultsWrapper:
    data = data.dropna()
    model = smf.logit(formula, data=data)
    return model.fit(cov_type="HC1")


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


df = pd.read_pickle(
     "C:\\folders\\final-project-abdullahmehta\\bld\\data\\merged_data.pickle"
 )
# print(df.dtypes)
# print(df.income.value_counts())

# ols_formula = (
#     "trust_most_numerical ~ C(actively_religious) + C(currently_religious) + health + income "
#     "+ age + age_square + education + C(gender)"
# )

# ols_results = fit_ols_model(df, ols_formula)
# print(ols_results.summary())

predictors = ["actively_religious", "currently_religious", "health", 
              "income", "age", "age_square", "education", "gender"]

rf_results = fit_random_forest(df, "trust_most_numerical", predictors)