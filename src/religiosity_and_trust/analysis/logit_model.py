import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import BinaryResultsWrapper

def fit_logit_model(
    data: pd.DataFrame,
    formula: str,
    subset_cols: list[str],
) -> BinaryResultsWrapper:
    data_model = data.dropna(subset=subset_cols)
    model = smf.logit(formula, data=data_model, missing="drop")
    return model.fit(cov_type="HC1")

