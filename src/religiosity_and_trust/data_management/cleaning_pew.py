from pathlib import Path

import pandas as pd

this_dir = Path().cwd().parent
raw_file = this_dir / "data" / "pew_data.csv"
raw = pd.read_csv(raw_file)


def clean_pew_data(raw):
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
    return df


def remove_commas_from_number(series):
    _fail_if_series_not_string(series)
    return series.str.replace(",", "")


def rename_countries(series):
    return series.replace(
        {
            "United Kingdom": "Great Britain",
            "United States": "United States of America",
        }
    )


def convert_majority_category(series):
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


def _fail_if_series_not_string(series):
    if not pd.api.types.is_string_dtype(series):
        msg = f"{series.name} is not of string dtype."
        raise ValueError(msg)


def _fail_if_other_categories(series, valid_categories):
    if not all(val in valid_categories for val in series.unique()):
        msg = f"{series.name} contains invalid categories."
        raise ValueError(msg)
