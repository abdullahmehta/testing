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
