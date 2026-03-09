"""Function to create nicely formatted regression tables with Stargazer."""

from stargazer.stargazer import Stargazer
from statsmodels.regression.linear_model import RegressionResultsWrapper


def make_stargazer(
    models: list[RegressionResultsWrapper],
    covariate_order: list[str],
    covariate_rename: dict,
) -> Stargazer:
    """Creates a formatted Stargazer object for the given models.

    Args:
        models (list): A list of estimation results.
        covariate_order (list): A list of covariate names to be displayed.
        covariate_rename (dict): A dictionary mapping covariate names to display names.

    Returns:
        Stargazer: A Stargazer object ready to be rendered as a regression table.

    """
    _fail_if_not_regression_result(models)
    _fail_if_show_not_in_models(models, covariate_order)
    _fail_if_rename_keys_not_in_show(covariate_order, covariate_rename)

    sg = Stargazer(models)
    sg.covariate_order(covariate_order)
    sg.rename_covariates(covariate_rename)
    sg.add_line("Country fixed effects", ["Yes"] * len(models))
    sg.add_line("Robust SE (HC1)", ["Yes"] * len(models))
    return sg


# Error handling


def _fail_if_not_regression_result(models):
    """Raise TypeError if any element in models is not a RegressionResultsWrapper."""
    for i, model in enumerate(models):
        if not isinstance(model, RegressionResultsWrapper):
            error_msg = (
                f"Expected a RegressionResultsWrapper at index {i}, "
                f"but got {type(model).__name__}"
            )
            raise TypeError(error_msg)


def _fail_if_show_not_in_models(models, show):
    """Raise KeyError if any variable in show is not found in any model's parameters."""
    all_params = set().union(*[set(model.params.index) for model in models])
    missing = [var for var in show if var not in all_params]
    if missing:
        error_msg = f"Variables in 'show' not found in any model: {missing}"
        raise KeyError(error_msg)


def _fail_if_rename_keys_not_in_show(show, rename):
    """Raise KeyError if any rename key is not present in show."""
    missing = [key for key in rename if key not in show]
    if missing:
        error_msg = f"Rename keys not found in 'show': {missing}"
        raise KeyError(error_msg)
