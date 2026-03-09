"""Functions to clean the raw WVS data."""

from typing import NamedTuple

import numpy as np
import pandas as pd


class MissingCodes(NamedTuple):
    GENERAL_RANGE: range = range(0, -10, -1)
    RELIGIOUS_DENOMINATION_RANGE: range = range(-1, -10, -1)
    MIN: int = -9


class CategoricalRanges(NamedTuple):
    RELIGIOUS_DENOMINATION_MIN: int = 0
    RELIGIOUS_DENOMINATION_MAX: int = 9
    RELIGIOUS_PARTICIPATION_MIN: int = 1
    RELIGIOUS_PARTICIPATION_MAX: int = 7
    ACTIVELY_RELIGIOUS: range = range(1, 3, 1)
    NOT_ACTIVELY_RELIGIOUS: range = range(3, 8, 1)
    CURRENTLY_RELIGIOUS: range = range(3, 6, 1)
    NOT_CURRENTLY_RELIGIOUS: tuple = (1, 2, 6, 7)


class ReligionCategories(NamedTuple):
    CHRISTIAN: tuple = (1, 2, 3, 8)
    JEWISH: tuple = (4,)
    MUSLIM: tuple = (5,)
    HINDU: tuple = (6,)
    BUDDHIST: tuple = (7,)
    OTHER: tuple = (9,)
    NONE: tuple = (0,)


# DATA CLEANING FUNCTION
def clean_wvs_data(
    raw: pd.DataFrame, metadata: pd.io.stata.StataReader
) -> pd.DataFrame:
    """Cleans the raw WVS data on religiosity and trust.

    Args:
        raw (pd.DataFrame): Raw data to be cleaned.
        metadata (pd.io.stata.StataReader): Metadata with labels.

    Returns:
        pd.DataFrame: The cleaned data.

    """
    df = pd.DataFrame(index=raw.index)
    df["education"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q275R"]), metadata.value_labels()["Q275R"]
    )
    df["education_numerical"] = df["education"].cat.codes.replace(-1, np.nan)
    df["age"] = clean_missing(raw["Q262"]).astype(pd.Int16Dtype())
    df["age_square"] = clean_missing(raw["Q262"]).astype(pd.Int16Dtype()) ** 2
    df["income"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q288R"]),
        metadata.value_labels()["Q288R"],
    )
    df["income_numerical"] = df["income"].cat.codes.replace(-1, np.nan)
    df["health"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q47"]), metadata.value_labels()["Q47"]
    )
    df["health_numerical"] = df["health"].cat.codes.replace(-1, np.nan)
    df["gender"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q260"]),
        metadata.value_labels()["Q260"],
    )
    df["gender_numerical"] = df["gender"].cat.codes.replace(-1, np.nan)
    df["trust_most"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q57"]), metadata.value_labels()["Q57"]
    )
    df["trust_most_numerical"] = df["trust_most"].cat.codes.replace(-1, np.nan)
    df["trust_personally"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q60"]), metadata.value_labels()["Q60"]
    )
    df["trust_personally_numerical"] = df["trust_personally"].cat.codes.replace(
        -1, np.nan
    )
    df["trust_strangers"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q61"]), metadata.value_labels()["Q61"]
    )
    df["trust_strangers_numerical"] = df["trust_strangers"].cat.codes.replace(
        -1, np.nan
    )
    df["religious_denomination"] = convert_religious_denomination_category(
        clean_missing_religious_denomination(raw["Q289"])
    )
    df["religious_denomination_numerical"] = df[
        "religious_denomination"
    ].cat.codes.replace(-1, np.nan)
    df["actively_religious"] = convert_actively_religious_category(
        clean_missing(raw["Q171"])
    )
    df["actively_religious_numerical"] = df["actively_religious"].cat.codes.replace(
        -1, np.nan
    )
    df["currently_religious"] = convert_currently_religious_category(
        clean_missing(raw["Q171"])
    )
    df["currently_religious_numerical"] = df["currently_religious"].cat.codes.replace(
        -1, np.nan
    )
    df["country"] = convert_variables_category_metadata_labels(
        clean_missing(raw["C_COW_NUM"]), metadata.value_labels()["C_COW_NU"]
    )
    df["country_numerical"] = df["country"].cat.codes.replace(-1, np.nan)
    return df


# HELPER FUNCTIONS
MISSING_CODES = MissingCodes()
CATEGORICAL_RANGES = CategoricalRanges()
RELIGION_CATEGORIES = ReligionCategories()


def clean_missing(series: pd.Series) -> pd.Series:
    """Cleans missing values in a numeric series."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_less_than_min(series, MISSING_CODES.MIN)
    return series.replace([0, *MISSING_CODES.GENERAL_RANGE], pd.NA).astype(
        pd.Int16Dtype()
    )


def clean_missing_religious_denomination(series: pd.Series) -> pd.Series:
    """Cleans missing values in the religious denomination series."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_less_than_min(series, MISSING_CODES.MIN)
    return series.replace([*MISSING_CODES.RELIGIOUS_DENOMINATION_RANGE], pd.NA).astype(
        pd.Int16Dtype()
    )


def convert_variables_category_metadata_labels(
    series: pd.Series, labels_dict: dict
) -> pd.Series:
    """Converts a numeric series to a categorical series using metadata labels."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_floating_point(series)
    sr = series.astype(pd.Int16Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(labels_dict)


def convert_religious_denomination_category(series: pd.Series) -> pd.Series:
    """Converts the religious denomination numeric series to a categorical series."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CATEGORICAL_RANGES.RELIGIOUS_DENOMINATION_MIN,
        CATEGORICAL_RANGES.RELIGIOUS_DENOMINATION_MAX,
    )
    sr = series.replace(RELIGION_CATEGORIES.CHRISTIAN, 1)
    sr = sr.replace(RELIGION_CATEGORIES.JEWISH, 2)
    sr = sr.replace(RELIGION_CATEGORIES.MUSLIM, 3)
    sr = sr.replace(RELIGION_CATEGORIES.HINDU, 4)
    sr = sr.replace(RELIGION_CATEGORIES.BUDDHIST, 5)
    sr = sr.replace(RELIGION_CATEGORIES.OTHER, 6)
    sr = sr.replace(RELIGION_CATEGORIES.NONE, 7)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {
            1: "Christian",
            2: "Jewish",
            3: "Muslim",
            4: "Hindu",
            5: "Buddhist",
            6: "Other",
            7: "None",
        }
    )


def convert_actively_religious_category(series: pd.Series) -> pd.Series:
    """Converts the actively religious numeric series to a categorical series."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CATEGORICAL_RANGES.RELIGIOUS_PARTICIPATION_MIN,
        CATEGORICAL_RANGES.RELIGIOUS_PARTICIPATION_MAX,
    )
    sr = series.replace(CATEGORICAL_RANGES.ACTIVELY_RELIGIOUS, 2)
    sr = sr.replace(CATEGORICAL_RANGES.NOT_ACTIVELY_RELIGIOUS, 1)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {2: "Yes", 1: "No"},
    )


def convert_currently_religious_category(series: pd.Series) -> pd.Series:
    """'Converts the currently religious numeric series to a categorical series."""
    _fail_if_series_not_numeric(series)
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CATEGORICAL_RANGES.RELIGIOUS_PARTICIPATION_MIN,
        CATEGORICAL_RANGES.RELIGIOUS_PARTICIPATION_MAX,
    )
    sr = series.replace(CATEGORICAL_RANGES.NOT_CURRENTLY_RELIGIOUS, 1)
    sr = sr.replace(CATEGORICAL_RANGES.CURRENTLY_RELIGIOUS, 2)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {1: "No", 2: "Yes"},
    )


# Error handling


def _fail_if_series_not_numeric(series: pd.Series):
    """Checks if a series is of numeric dtype and raises an error if not."""
    if not pd.api.types.is_numeric_dtype(series):
        msg = f"{series.name} is not numeric."
        raise ValueError(msg)


def _fail_if_series_floating_point(series: pd.Series):
    """Checks if a series is of floating point dtype  and raises an error if so."""
    if pd.api.types.is_float_dtype(series):
        msg = f"{series.name} is floating point."
        raise ValueError(msg)


def _fail_if_series_less_than_min(series: pd.Series, minimum: int):
    """Checks if a series has values less than a minimum and raises an error if so."""
    invalid_rows = []

    for i, value in enumerate(series):
        if pd.isna(value):
            continue

        if value < minimum:
            invalid_rows.append(i)

    if invalid_rows:
        report = f"{series.name} has values less than {minimum}:\n"
        for i in invalid_rows:
            report += f" Row {i} has value {series.iloc[i]}\n"
        raise ValueError(report)


def _fail_if_series_outside_categorical_range(
    series: pd.Series, minimum: int, maximum: int
):
    """Checks if series has values outside a discrete range and raises error if so."""
    invalid_rows = []

    for i, value in enumerate(series):
        if pd.isna(value):
            continue

        if value < minimum or value > maximum:
            invalid_rows.append(i)

    if invalid_rows:
        report = f"{series.name} has values outside range {minimum} to {maximum}:\n"
        for i in invalid_rows:
            report += f" Row {i} has value {series.iloc[i]}\n"
        raise ValueError(report)
