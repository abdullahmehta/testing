"""Functions for fitting linear regression models with country fixed effects."""

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from statsmodels.regression.linear_model import RegressionResultsWrapper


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


df = pd.read_pickle(
    "C:\\folders\\final-project-abdullahmehta\\bld\\data\\merged_data.pickle"
)
print(df.dtypes)
print(df.income.value_counts())

ols_formula = (
    "trust_most_numerical ~ C(actively_religious) + C(currently_religious) + health + income "
    "+ age + age_square + education + C(gender)"
)

ols_results = fit_ols_model(df, ols_formula)
print(ols_results.summary())
