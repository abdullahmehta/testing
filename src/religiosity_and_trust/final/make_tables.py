"""Utilities to create nicely formatted regression tables with Stargazer."""

import pandas as pd
from stargazer.stargazer import Stargazer


def _make_stargazer(models, show, rename):
    sg = Stargazer(models)
    sg.covariate_order(show)
    sg.rename_covariates(rename)
    sg.add_line("Country fixed effects", ["Yes"] * len(models))
    sg.add_line("Robust SE (HC1)", ["Yes"] * len(models))
    return sg


model = pd.read_pickle(
    r"C:\folders\final-project-abdullahmehta\bld\estimation_results\trust_most_ols.pickle"
)
models = [model]  # <-- IMPORTANT: Stargazer needs a list


show = [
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
    "C(gender)[T.Female]",  # adjust if needed
]

rename = {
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
    "C(gender)[T.Female]": "Female",  # adjust if needed
}

sg = _make_stargazer(models, show, rename)
latex = sg.render_latex()
