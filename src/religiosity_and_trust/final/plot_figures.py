import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure


def plot_feature_importance(importance_df: pd.DataFrame) -> Figure:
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
    model_1,
    model_2,
    model_3,
    var: str,
) -> Figure:
    models = [model_1, model_2, model_3]
    variable_name = var.split("C(")[1].split(")")[0].replace("_", " ").title()
    rows = []

    for model in models:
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
