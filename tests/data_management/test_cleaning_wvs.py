import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from religiosity_and_trust.data_management.cleaning_wvs import (
    clean_missing,
    clean_missing_religious_denomination,
    convert_actively_religious_category,
    convert_currently_religious_category,
    convert_religious_denomination_category,
    convert_variables_category_metadata_labels,
)


# Testing with assert functions
def test_clean_missing():
    raw = pd.Series([0, 2, -1, 3, -2, 4])
    result = clean_missing(raw)
    expected = pd.Series([pd.NA, 2, pd.NA, 3, pd.NA, 4], dtype=result.dtype)
    assert_series_equal(result, expected)


def test_clean_missing_religious_denomination():
    raw = pd.Series([0, 2, -1, 3, -2, 4])
    result = clean_missing_religious_denomination(raw)
    expected = pd.Series([0, 2, pd.NA, 3, pd.NA, 4], dtype=result.dtype)
    assert_series_equal(result, expected)


def test_convert_variables_category_metadata_labels():
    raw = pd.Series([1, 2, 3])
    metadata_labels = {1: "Low", 2: "Medium", 3: "High"}
    result = convert_variables_category_metadata_labels(raw, metadata_labels)
    expected = pd.Series(["Low", "Medium", "High"], dtype="category")
    assert_series_equal(result, expected, check_category_order=False)


def test_convert_religious_denomination_category():
    raw = pd.Series([1, 2, 3, 4, 5, 6, 7])
    expected = pd.Series(
        [
            "Christian",
            "Christian",
            "Christian",
            "Jewish",
            "Muslim",
            "Hindu",
            "Buddhist",
        ],
        dtype="category",
    )
    result = convert_religious_denomination_category(raw)
    assert_series_equal(result, expected, check_category_order=False)


def test_convert_actively_religious_category():
    raw = pd.Series([1, 2, 3, 4])
    expected = pd.Series(["Yes", "Yes", "No", "No"], dtype="category")
    result = convert_actively_religious_category(raw)
    assert_series_equal(result, expected)


def test_convert_currently_religious_category():
    raw = pd.Series([1, 2, 3, 4, 7])
    expected = pd.Series(["No", "No", "Yes", "Yes", "No"], dtype="category")
    result = convert_currently_religious_category(raw)
    assert_series_equal(result, expected)


# testing with pytest.raises for error handling
@pytest.mark.parametrize(
    "data", [[0, 2, 1, 3, 2, 4, -10], [1, "abc", 3, "def", 5, 6, 7]]
)
def test_clean_missing_invalid_data(data: list) -> None:
    with pytest.raises(ValueError, match=r"is not numeric|has values less than"):
        clean_missing(pd.Series(data))


@pytest.mark.parametrize("data", [[0, 1, 3, 2, 4, -10], [1, "abc", 3, "def", 5, 6, 7]])
def test_clean_missing_religious_denomination_invalid_data(data: list) -> None:
    with pytest.raises(ValueError, match=r"is not numeric|has values less than"):
        clean_missing_religious_denomination(pd.Series(data))


@pytest.mark.parametrize(
    ("data", "metadata_labels"),
    [
        ([1, 2.5, 3], {1: "Low", 2: "Medium", 3: "High"}),
        ([1, 2, 2.2], {1: "Low", 2: "Medium", 3: "High"}),
        ([1, "abc", 3], {1: "Low", 2: "Medium", 3: "High"}),
    ],
)
def test_convert_variables_category_metadata_labels_invalid_data(
    data: list, metadata_labels: dict
) -> None:
    with pytest.raises(ValueError, match=r"is floating point|is not numeric"):
        convert_variables_category_metadata_labels(pd.Series(data), metadata_labels)


@pytest.mark.parametrize("data", [[-1, 1], [1, "abc", "def"], [1, 10], [1, 1.2]])
def test_convert_religious_denomination_category_invalid_data(data: list) -> None:
    with pytest.raises(
        ValueError,
        match=r"is not numeric|is floating point|has values outside range",
    ):
        convert_religious_denomination_category(pd.Series(data))


@pytest.mark.parametrize(
    "data",
    [
        [0, 1],
        [1, 10],
        [1, "abc"],
        [1, 2.5],
    ],
)
def test_convert_actively_religious_category_invalid_data(data: list) -> None:
    with pytest.raises(
        ValueError,
        match=r"is not numeric|is floating point|has values outside range",
    ):
        convert_actively_religious_category(pd.Series(data))


@pytest.mark.parametrize(
    "data",
    [
        [0, 1],
        [1, 10],
        [1, "abc"],
        [1, 2.5],
    ],
)
def test_convert_currently_religious_category_invalid_data(data: list) -> None:
    with pytest.raises(
        ValueError,
        match=r"is not numeric|is floating point|has values outside range",
    ):
        convert_currently_religious_category(pd.Series(data))
