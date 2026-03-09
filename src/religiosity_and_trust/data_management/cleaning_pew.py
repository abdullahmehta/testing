"""Functions to clean the raw Pew data."""

import numpy as np
import pandas as pd


def clean_pew_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Cleans the raw Pew data on religiosity and trust.

    Args:
        raw (pd.DataFrame): The raw data to be cleaned.

    Returns:
        pd.DataFrame: The cleaned data.

    """
    df = pd.DataFrame(index=raw.index)
    df["country"] = raw["Country"].astype("category")
    df["christian"] = remove_commas_from_number(raw["Christians"]).astype(
        pd.Int64Dtype()
    )
    df["muslim"] = remove_commas_from_number(raw["Muslims"]).astype(pd.Int64Dtype())
    df["religiously_unaffiliated"] = remove_commas_from_number(
        raw["Religiously_unaffiliated"]
    ).astype(pd.Int64Dtype())
    df["buddhist"] = remove_commas_from_number(raw["Buddhists"]).astype(pd.Int64Dtype())
    df["hindu"] = remove_commas_from_number(raw["Hindus"]).astype(pd.Int64Dtype())
    df["jew"] = remove_commas_from_number(raw["Jews"]).astype(pd.Int64Dtype())
    df["other_religion"] = remove_commas_from_number(raw["Other_religions"]).astype(
        pd.Int64Dtype()
    )
    df["majority_rel"] = convert_majority_category(
        df[
            [
                "christian",
                "muslim",
                "religiously_unaffiliated",
                "buddhist",
                "hindu",
                "jew",
                "other_religion",
            ]
        ].idxmax(axis=1)
    )
    df["majority_rel_numerical"] = df["majority_rel"].cat.codes.replace(-1, np.nan)
    return df


def remove_commas_from_number(series: pd.Series) -> pd.Series:
    """Removes commas from a string series representing numbers."""
    _fail_if_series_not_string(series)
    return series.str.replace(",", "")


def rename_countries(series: pd.Series) -> pd.Series:
    """Renames countries in a series."""
    _fail_if_series_not_string(series)
    return series.replace(
        {
            "United Kingdom": "Great Britain",
            "United States": "United States of America",
        }
    )


def convert_majority_category(series: pd.Series):
    """Converts the majority religion category to a more readable format."""
    _fail_if_other_categories(
        series,
        [
            "christian",
            "muslim",
            "religiously_unaffiliated",
            "buddhist",
            "hindu",
            "jew",
            "other_religion",
        ],
    )
    sr = series.astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {
            "christian": "Christian",
            "muslim": "Muslim",
            "religiously_unaffiliated": "None",
            "buddhist": "Buddhist",
            "hindu": "Hindu",
            "jew": "Jewish",
            "other_religion": "Other",
        }
    )


# Error handling


def _fail_if_series_not_string(series: pd.Series):
    """Checks if a series is of string dtype and raises an error if not."""
    if not pd.api.types.is_string_dtype(series):
        msg = f"{series.name} is not of string dtype."
        raise ValueError(msg)


def _fail_if_other_categories(series: pd.Series, valid_categories: list[str]):
    """Checks if a series contains only valid categories and raises an error if not."""
    if not all(val in valid_categories for val in series.unique()):
        msg = f"{series.name} contains invalid categories."
        raise ValueError(msg)
