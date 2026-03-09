"""Tasks running the core OLS, logit, and random forest models."""

from pathlib import Path

import pandas as pd
import pytask

from religiosity_and_trust.analysis.random_forest_model import (
    calculate_feature_importance,
    fit_random_forest,
)
from religiosity_and_trust.analysis.regression_models import (
    fit_logit_model,
    fit_ols_model,
)
from religiosity_and_trust.config import BLD, SRC

RHS_REGRESSION: str = (
    "C(actively_religious) + C(currently_religious) + health + income "
    "+ age + age_square + education + C(gender) + C(country)"
)

REGRESSION_FORMULAS: dict[str, str] = {
    "trust_most": f"trust_most_numerical ~ {RHS_REGRESSION}",
    "trust_personally": f"trust_personally_numerical ~ {RHS_REGRESSION}",
    "trust_strangers": f"trust_strangers_numerical ~ {RHS_REGRESSION}",
}

INDEPENDENT_VARIABLES_REGRESSION: list[str] = [
    "actively_religious",
    "currently_religious",
    "health",
    "income",
    "age",
    "age_square",
    "education",
    "gender",
    "country",
]

INDEPENDENT_VARIABLES_RANDOM_FOREST: list[str] = [
    "actively_religious_numerical",
    "currently_religious_numerical",
    "health_numerical",
    "income_numerical",
    "age",
    "age_square",
    "education_numerical",
    "gender_numerical",
    "country_numerical",
    "majority_rel_numerical",
    "religious_denomination_numerical",
]


for model_name, formula in REGRESSION_FORMULAS.items():
    subset_cols = [formula.split("~")[0].strip(), *INDEPENDENT_VARIABLES_REGRESSION]
    produces = BLD / "estimation_results" / f"{model_name}_ols.pickle"

    @pytask.task(id=model_name + "_ols")
    def task_fit_ols_model(
        script: Path = SRC / "analysis" / "regression_models.py",
        data: Path = BLD / "data" / "merged_data.pickle",
        produces: Path = produces,
        formula: str = formula,
        subset_cols: list[str] = subset_cols,
    ) -> None:
        df = pd.read_pickle(data)
        results = fit_ols_model(df, formula, subset_cols=subset_cols)
        results.save(produces)


@pytask.task(id="trust_most_logit")
def task_fit_trust_most_logit(
    script: Path = SRC / "analysis" / "regression_models.py",
    data: Path = BLD / "data" / "merged_data.pickle",
    produces: Path = BLD / "estimation_results" / "trust_most_logit.pickle",
) -> None:
    df = pd.read_pickle(data)

    formula = REGRESSION_FORMULAS["trust_most"]
    subset_cols = [formula.split("~")[0].strip(), *INDEPENDENT_VARIABLES_REGRESSION]

    results = fit_logit_model(df, formula, subset_cols=subset_cols)
    results.save(produces)


@pytask.task(id="random_forest")
def task_fit_random_forest(
    script: Path = SRC / "analysis" / "random_forest_model.py",
    data: Path = BLD / "data" / "merged_data.pickle",
    produces: Path = BLD / "random_forest_output" / "random_forest_trust_most.pickle",
) -> None:
    df = pd.read_pickle(data)

    outcome = "trust_most_numerical"
    predictors = INDEPENDENT_VARIABLES_RANDOM_FOREST

    model = fit_random_forest(
        df,
        outcome=outcome,
        predictors=predictors,
    )

    pd.to_pickle(model, produces)


@pytask.task(id="feature_importance")
def task_calculate_feature_importance(
    script: Path = SRC / "analysis" / "random_forest_model.py",
    model_path: Path = BLD / "random_forest_output" / "random_forest_trust_most.pickle",
    produces: Path = BLD / "random_forest_output" / "feature_importance_trust_most.csv",
) -> None:
    model = pd.read_pickle(model_path)
    importance_df = calculate_feature_importance(model)
    importance_df.to_csv(produces, index=False)
