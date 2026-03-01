"""Tasks creating LaTeX regression tables (OLS + Logit)."""

from pathlib import Path

import pandas as pd
import pytask

from religiosity_and_trust.config import BLD, DOCUMENTS, SRC
from religiosity_and_trust.final.make_tables import make_stargazer


SHOW = [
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

RENAME = {
    "C(actively_religious)[T.Yes]": "Actively religious (Yes)",
    "C(currently_religious)[T.Yes]": "Currently religious (Yes)",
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


OLS_MODELS = ["trust_most", "trust_personally", "trust_strangers"]

for name in OLS_MODELS:
    model_path = BLD / "estimation_results" / f"{name}_ols.pickle"
    produces = DOCUMENTS / "tables" / f"{name}_ols.tex"

    @pytask.task(id=f"table_{name}_ols")
    def task_create_ols_table(
        script: Path = SRC / "final" / "make_tables.py",
        model_path: Path = model_path,
        produces: Path = produces,
        show: list[str] = SHOW,
        rename: dict[str, str] = RENAME,
    ) -> None:
        model = pd.read_pickle(model_path)
        sg = make_stargazer([model], show=show, rename=rename)
        latex = sg.render_latex()

        produces.parent.mkdir(parents=True, exist_ok=True)
        produces.write_text(latex, encoding="utf-8")


@pytask.task(id="table_trust_most_logit")
def task_create_logit_table(
    script: Path = SRC / "final" / "make_tables.py",
    model_path: Path = BLD / "estimation_results" / "trust_most_logit.pickle",
    produces: Path = DOCUMENTS / "tables" / "trust_most_logit.tex",
    show: list[str] = SHOW,
    rename: dict[str, str] = RENAME,
) -> None:
    model = pd.read_pickle(model_path)
    sg = make_stargazer([model], show=show, rename=rename)
    latex = sg.render_latex()

    produces.parent.mkdir(parents=True, exist_ok=True)
    produces.write_text(latex, encoding="utf-8")