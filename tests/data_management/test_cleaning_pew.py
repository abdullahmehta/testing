import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from religiosity_and_trust.data_management.cleaning_pew import (
    convert_majority_category,
    remove_commas_from_number,
    rename_countries,
)


# Testing with assert functions
def test_remove_commas_from_number():
    raw = pd.Series(["1,000", "2,500", "3,000"])
    expected = pd.Series(["1000", "2500", "3000"])
    result = remove_commas_from_number(raw)
    assert_series_equal(result, expected)


def test_rename_countries():
    raw = pd.Series(["United Kingdom", "United States", "France"])
    expected = pd.Series(["Great Britain", "United States of America", "France"])
    result = rename_countries(raw)
    assert_series_equal(result, expected)


def test_convert_majority_category():
    raw = pd.Series(
        [
            "christian",
            "muslim",
            "religiously_unaffiliated",
            "buddhist",
            "hindu",
            "jew",
            "other_religion",
        ]
    )
    expected = pd.Series(
        ["Christian", "Muslim", "None", "Buddhist", "Hindu", "Jewish", "Other"],
        dtype="category",
    )
    result = convert_majority_category(raw)
    assert_series_equal(result, expected, check_category_order=False)


# testing with pytest.raises for error handling
@pytest.mark.parametrize(
    "data",
    [
        ["buddhist", "hindu", "jew", "other_religion", "abc"],
        ["buddhist", "hindu", "jew", "other_religion", 123],
    ],
)
def test_convert_majority_category_invalid_data(data: list) -> None:
    with pytest.raises(ValueError, match=r"contains invalid categories"):
        convert_majority_category(pd.Series(data))


@pytest.mark.parametrize("data", [["1,000", "2,500", 3000], ["1,000", "2,500", None]])
def test_remove_commas_from_number_invalid_data(data: list) -> None:
    with pytest.raises(ValueError, match=r"is not of string dtype"):
        remove_commas_from_number(pd.Series(data))


@pytest.mark.parametrize("data", [["1,000", "2,500", 3000], ["1,000", "2,500", None]])
def test_rename_countries_invalid_data(data: list) -> None:
    with pytest.raises(ValueError, match=r"is not of string dtype"):
        rename_countries(pd.Series(data))
