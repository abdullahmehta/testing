import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper

def fit_logit_model(
    data: pd.DataFrame,
    formula: str,
) -> BinaryResultsWrapper:
    data = data.dropna()
    model = smf.logit(formula, data=data)
    return model.fit(cov_type="HC1")