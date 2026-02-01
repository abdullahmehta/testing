from pathlib import Path
from typing import NamedTuple

import pandas as pd

this_dir = Path().cwd().parent

raw_file = this_dir / "data" / "WVS_Cross-National_Wave_7_stata_v6_0.dta"
raw = pd.read_stata(raw_file, convert_categoricals=False)
metadata = pd.io.stata.StataReader(raw_file)


class MissingCodes(NamedTuple):
    NON_POLITY_RANGE: range = range(0, -10, -1)
    NON_POLITY_RELIGIOUS_DENOMINATION_RANGE: range = range(-1, -10, -1)
    MIN: int = -9
    POLITY: int = -9999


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
    MUSLIM: tuple = (4,)
    HINDU: tuple = (5,)
    BUDDHIST: tuple = (6,)
    OTHER: tuple = (7,)
    NONE: tuple = (9,)


# DATA CLEANING FUNCTION
def clean_data(raw, metadata):
    df = pd.DataFrame(index=raw.index)
    df["education"] = convert_variables_category_metadata_labels(
        clean_missing(raw["Q275R"]), metadata.value_labels()["Q275R"]
    )
    df["age"] = clean_missing(raw["Q262"]).astype(pd.Int16Dtype())
    df["age_square"] = clean_missing(raw["Q262"]).astype(pd.Int16Dtype()) ** 2
    df["income"] = convert_variables_category_metadata_labels(
        clean_missing_religious_denomination(raw["Q288R"]),
        metadata.value_labels()["Q288R"],
    )
    df["health"] = convert_variables_category_metadata_labels(
        clean_missing_religious_denomination(raw["Q47"]), metadata.value_labels()["Q47"]
    )
    df["gender"] = convert_variables_category_metadata_labels(
        clean_missing_religious_denomination(raw["Q260"]),
        metadata.value_labels()["Q260"],
    )
    df["trust"] = convert_variables_category_metadata_labels(
        clean_missing_religious_denomination(raw["Q57"]), metadata.value_labels()["Q57"]
    )
    df["religius_demonination"] = convert_religious_denomination_category(
        clean_missing_religious_denomination(raw["Q289"])
    )
    df["currently_religious"] = convert_currently_religious_category(
        clean_missing(raw["Q171"])
    )
    df["actively_religious"] = convert_actively_religious_category(
        clean_missing(raw["Q171"])
    )
    df["polity_score"] = clean_missing_polity(raw["polity"]).astype(pd.Int16Dtype())
    df["country"] = convert_variables_category_metadata_labels(
        clean_missing(raw["C_COW_NUM"]), metadata.value_labels()["C_COW_NU"]
    )
    return df


# HELPER FUNCTIONS
MissingCodes = MissingCodes()
CategoricalRanges = CategoricalRanges()
ReligionCategories = ReligionCategories()


def clean_missing(series):
    _fail_if_series_not_numeric(series)
    _fail_if_series_less_than_min(series, MissingCodes.MIN)
    return series.replace([0, *MissingCodes.NON_POLITY_RANGE], pd.NA)


def clean_missing_religious_denomination(series):
    _fail_if_series_not_numeric(series)
    _fail_if_series_less_than_min(series, MissingCodes.MIN)
    return series.replace(
        [*MissingCodes.NON_POLITY_RELIGIOUS_DENOMINATION_RANGE], pd.NA
    )


def clean_missing_polity(series):
    _fail_if_series_not_numeric(series)
    _fail_if_series_other_negative_values(series, MissingCodes.POLITY, MissingCodes.MIN)
    return series.replace(MissingCodes.POLITY, pd.NA)


def convert_variables_category_metadata_labels(series, labels_dict):
    _fail_if_series_floating_point(series)
    sr = series.astype(pd.Int16Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(labels_dict)


def convert_religious_denomination_category(series):
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CategoricalRanges.RELIGIOUS_DENOMINATION_MIN,
        CategoricalRanges.RELIGIOUS_DENOMINATION_MAX,
    )
    sr = series.replace(ReligionCategories.CHRISTIAN, 1)
    sr = sr.replace(ReligionCategories.MUSLIM, 2)
    sr = sr.replace(ReligionCategories.HINDU, 3)
    sr = sr.replace(ReligionCategories.BUDDHIST, 4)
    sr = sr.replace(ReligionCategories.OTHER, 5)
    sr = sr.replace(ReligionCategories.NONE, 6)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {
            0: "None",
            1: "Christian",
            2: "Jew ",
            3: "Muslim  ",
            4: "Hindu",
            5: "Buddhist",
            6: "Other",
        }
    )


def convert_currently_religious_category(series):
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CategoricalRanges.RELIGIOUS_PARTICIPATION_MIN,
        CategoricalRanges.RELIGIOUS_PARTICIPATION_MAX,
    )
    sr = series.replace(CategoricalRanges.CURRENTLY_RELIGIOUS, 1)
    sr = sr.replace(CategoricalRanges.NOT_CURRENTLY_RELIGIOUS, 2)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {1: "Yes", 2: "No"},
    )


def convert_actively_religious_category(series):
    _fail_if_series_floating_point(series)
    _fail_if_series_outside_categorical_range(
        series,
        CategoricalRanges.RELIGIOUS_DENOMINATION_MIN,
        CategoricalRanges.RELIGIOUS_DENOMINATION_MAX,
    )
    sr = series.replace(CategoricalRanges.ACTIVELY_RELIGIOUS, 1)
    sr = sr.replace(CategoricalRanges.NOT_ACTIVELY_RELIGIOUS, 2)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {1: "Yes", 2: "No"},
    )


# FAIL FUNCTIONS
def _fail_if_series_not_numeric(series):
    if not pd.api.types.is_numeric_dtype(series):
        msg = f"{series.name} is not numeric."
        raise ValueError(msg)


def _fail_if_series_floating_point(series):
    if pd.api.types.is_float_dtype(series):
        msg = f"{series.name} is floating point."
        raise ValueError(msg)


def _fail_if_series_less_than_min(series, minimum):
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


def _fail_if_series_other_negative_values(series, value, minimum):
    invalid_rows = []

    for i, v in enumerate(series):
        if pd.isna(v):
            continue

        if v < minimum and v != value:
            invalid_rows.append(i)

    if invalid_rows:
        report = f"{series.name} has values less than {minimum} other than {value}:\n"
        for i in invalid_rows:
            report += f" Row {i} has value {series.iloc[i]}\n"
        raise ValueError(report)


def _fail_if_series_outside_categorical_range(series, minimum, maximum):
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
