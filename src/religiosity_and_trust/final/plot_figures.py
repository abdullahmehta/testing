"""Functions for plotting the results of the analyses."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from statsmodels.regression.linear_model import RegressionResultsWrapper


def plot_feature_importance(importance_df: pd.DataFrame) -> Figure:
    """Plots the feature importance from a random forest model.

    Args:
        importance_df (pd.DataFrame): A DataFrame with features and their importance.

    Returns:
        Figure: A matplotlib Figure object containing the feature importance plot.

    """
    _fail_if_not_dataframe(importance_df)
    _fail_if_empty_dataframe(importance_df)
    _fail_if_missing_importance_cols(importance_df)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        x="importance",
        y="feature",
        hue="feature",
        data=importance_df,
        ax=ax,
        palette="viridis",
        legend=False,
    )

    ax.set_title("Feature Importance from Random Forest Model")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    return fig


def plot_coef_ci(
    model_1: RegressionResultsWrapper,
    model_2: RegressionResultsWrapper,
    model_3: RegressionResultsWrapper,
    var: str,
) -> Figure:
    """Plots the coefficient and CI for a variable across three OLS models.

    Args:
        model_1: The first OLS model.
        model_2: The second OLS model.
        model_3: The third OLS model.
        var (str): The variable for which to plot coefficients and CI.

    Returns:
        Figure: A matplotlib Figure showing the coefficient and CI.

    """
    models = [("model_1", model_1), ("model_2", model_2), ("model_3", model_3)]

    for name, model in models:
        _fail_if_not_regression_result(model)
        _fail_if_var_not_in_model(model, var, name)

    variable_name = var.split("C(")[1].split(")")[0].replace("_", " ").title()
    rows = []

    for _name, model in models:
        coef = float(model.params[var])
        ci = model.conf_int(alpha=0.05)
        lo = float(ci.loc[var].iloc[0])
        hi = float(ci.loc[var].iloc[1])
        label = (
            model.model.endog_names.replace("_numerical", "").replace("_", " ").title()
        )

        rows.append({"label": label, "coef": coef, "lo": lo, "hi": hi})

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(df))

    ax.errorbar(
        x=list(x),
        y=df["coef"],
        yerr=[df["coef"] - df["lo"], df["hi"] - df["coef"]],
        fmt="o",
        capsize=6,
        elinewidth=2,
    )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("OLS estimates (95% CI)")
    ax.grid(visible=True, axis="y", alpha=0.3)
    ax.set_title(f"{variable_name} (95% CI)")

    fig.tight_layout()
    return fig


# Error handling
def _fail_if_not_dataframe(importance_df):
    """Raise TypeError if importance_df is not a pandas DataFrame."""
    if not isinstance(importance_df, pd.DataFrame):
        error_msg = f"Expected a DataFrame, but got {type(importance_df).__name__}"
        raise TypeError(error_msg)


def _fail_if_empty_dataframe(importance_df):
    """Raise ValueError if the DataFrame has no rows."""
    if importance_df.empty:
        error_msg = "DataFrame is empty — nothing to plot."
        raise ValueError(error_msg)


def _fail_if_missing_importance_cols(importance_df):
    """Raise KeyError if 'feature' or 'importance' columns are missing."""
    missing = [
        col for col in ["feature", "importance"] if col not in importance_df.columns
    ]
    if missing:
        error_msg = f"Required columns missing from DataFrame: {missing}"
        raise KeyError(error_msg)


def _fail_if_not_regression_result(model):
    """Raise TypeError if model is not a RegressionResultsWrapper."""
    if not isinstance(model, RegressionResultsWrapper):
        error_msg = "Expected a RegressionResultsWrapper"
        raise TypeError(error_msg)


def _fail_if_var_not_in_model(model, var, name):
    """Raise KeyError if var is not a parameter in the model."""
    if var not in model.params.index:
        error_msg = f"Variable '{var}' not found in {name} parameters."
        raise KeyError(error_msg)
