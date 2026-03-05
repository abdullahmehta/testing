"""Function to create nicely formatted regression tables with Stargazer."""

from stargazer.stargazer import Stargazer
from statsmodels.regression.linear_model import RegressionResultsWrapper


def make_stargazer(
    models: list[RegressionResultsWrapper], show: list[str], rename: dict
) -> Stargazer:
    """'Creates a formatted Stargazer object for the given models.

    Args:
        models (list): A list of estimation results.
        show (list): A list of covariate names to be displayed.
        rename (dict): A dictionary mapping covariate names to their display names.

    Returns:
        Stargazer: A Stargazer object ready to be rendered as a regression table.

    """
    sg = Stargazer(models)
    sg.covariate_order(show)
    sg.rename_covariates(rename)
    sg.add_line("Country fixed effects", ["Yes"] * len(models))
    sg.add_line("Robust SE (HC1)", ["Yes"] * len(models))
    return sg
