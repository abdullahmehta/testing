"""Tasks creating LaTeX regression tables (OLS + Logit) and figures."""

from pathlib import Path

import pandas as pd
import pytask

from religiosity_and_trust.config import BLD, DOCUMENTS, SRC
from religiosity_and_trust.final.make_tables import make_stargazer
from religiosity_and_trust.final.plot_figures import (
    plot_coef_ci,
    plot_feature_importance,
)

COVARIATE_ORDER = [
    "C(actively_religious)[T.Yes]",
    "C(currently_religious)[T.Yes]",
    "health[T.Good]",
    "health[T.Fair]",
    "health[T.Poor]",
    "income[T.Medium]",
    "income[T.High]",
    "education[T.Middle]",
    "education[T.Higher]",
    "age",
    "age_square",
    "C(gender)[T.Female]",
]

COVARIATE_RENAME = {
    "C(actively_religious)[T.Yes]": "Actively religious",
    "C(currently_religious)[T.Yes]": "Currently religious",
    "health[T.Good]": "Health (Good)",
    "health[T.Fair]": "Health (Fair)",
    "health[T.Poor]": "Health (Poor)",
    "income[T.Medium]": "Income (Medium)",
    "income[T.High]": "Income (High)",
    "education[T.Middle]": "Education (Middle)",
    "education[T.Higher]": "Education (Higher)",
    "age": "Age",
    "age_square": "Age squared",
    "C(gender)[T.Female]": "Female",
}


@pytask.task(id="table_ols_combined")
def task_create_ols_table(
    script: Path = SRC / "final" / "make_tables.py",
    trust_most: Path = BLD / "estimation_results" / "trust_most_ols.pickle",
    trust_personally: Path = BLD / "estimation_results" / "trust_personally_ols.pickle",
    trust_strangers: Path = BLD / "estimation_results" / "trust_strangers_ols.pickle",
    produces: Path = DOCUMENTS / "tables" / "ols_results.html",
    covariate_order: list[str] = COVARIATE_ORDER,
    covariate_rename: dict[str, str] = COVARIATE_RENAME,
) -> None:
    models = [
        pd.read_pickle(trust_most),
        pd.read_pickle(trust_personally),
        pd.read_pickle(trust_strangers),
    ]
    sg = make_stargazer(
        models, covariate_order=covariate_order, covariate_rename=covariate_rename
    )
    sg.custom_columns(["Trust Most", "Trust Personally", "Trust Strangers"], [1, 1, 1])
    html = sg.render_html()
    produces.write_text(html, encoding="utf-8")


@pytask.task(id="table_trust_most_logit")
def task_create_logit_table(
    script: Path = SRC / "final" / "make_tables.py",
    model_path: Path = BLD / "estimation_results" / "trust_most_logit.pickle",
    produces: Path = DOCUMENTS / "tables" / "logit_result.html",
    covariate_order: list[str] = COVARIATE_ORDER,
    covariate_rename: dict[str, str] = COVARIATE_RENAME,
) -> None:
    model = pd.read_pickle(model_path)
    sg = make_stargazer(
        [model], covariate_order=covariate_order, covariate_rename=covariate_rename
    )
    html = sg.render_html()

    produces.write_text(html, encoding="utf-8")


@pytask.task(id="plot_random_forest_feature_importance")
def task_plot_random_forest_feature_importance(
    script: Path = SRC / "final" / "plot_figures.py",
    importance_path: Path = BLD
    / "random_forest_output"
    / "feature_importance_trust_most.csv",
    produces: Path = DOCUMENTS / "public" / "feature_importance_trust_most.png",
) -> None:
    importance_df = pd.read_csv(importance_path)
    fig = plot_feature_importance(importance_df)
    fig.savefig(produces, dpi=300, bbox_inches="tight")


for var in ["C(actively_religious)[T.Yes]", "C(currently_religious)[T.Yes]"]:
    var_name = var.split("(")[1].split(")")[0]

    @pytask.task(id=f"plot_ols_coef_ci_{var}")
    def task_plot_ols_coef_ci(
        script: Path = SRC / "final" / "plot_figures.py",
        model_1_path: Path = BLD / "estimation_results" / "trust_most_ols.pickle",
        model_2_path: Path = BLD / "estimation_results" / "trust_personally_ols.pickle",
        model_3_path: Path = BLD / "estimation_results" / "trust_strangers_ols.pickle",
        var: str = var,
        produces: Path = DOCUMENTS / "public" / f"{var_name}_coef_ci.png",
    ) -> None:
        model_1 = pd.read_pickle(model_1_path)
        model_2 = pd.read_pickle(model_2_path)
        model_3 = pd.read_pickle(model_3_path)

        fig = plot_coef_ci(model_1, model_2, model_3, var)
        fig.savefig(produces, dpi=300, bbox_inches="tight")
