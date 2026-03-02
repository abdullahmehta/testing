import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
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
        legend=False
    )

    ax.set_title("Feature Importance from Random Forest Model")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    return fig