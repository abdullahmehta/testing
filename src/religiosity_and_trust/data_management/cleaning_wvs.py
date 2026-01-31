from pathlib import Path

import pandas as pd

this_dir = Path().cwd().parent

raw_file = this_dir / "data" / "WVS_Cross-National_Wave_7_stata_v6_0.dta"
raw = pd.read_stata(raw_file, convert_categoricals=False)
metadata = pd.io.stata.StataReader(raw_file)


# DATA CLEANING FUNCTION
def clean_data(raw, metadata):
    df = pd.DataFrame(index=raw.index)
    df["education"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["Q275R"]), metadata.value_labels()["Q275R"]
    )
    df["age"] = clean_missing_non_polity(raw["Q262"]).astype(pd.Int16Dtype())
    df["age_square"] = (
        clean_missing_non_polity(raw["Q262"]).astype(pd.Int16Dtype()) ** 2
    )
    df["income"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["Q288R"]), metadata.value_labels()["Q288R"]
    )
    df["health"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["Q47"]), metadata.value_labels()["Q47"]
    )
    df["gender"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["Q260"]), metadata.value_labels()["Q260"]
    )
    df["trust"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["Q57"]), metadata.value_labels()["Q57"]
    )
    df["religius_demonination"] = convert_religious_denomination_category(
        clean_missing_non_polity(raw["Q289"])
    )
    df["currently_religious"] = convert_currently_religious_category(
        clean_missing_non_polity(raw["Q171"])
    )
    df["actively_religious"] = convert_actively_religious_category(
        clean_missing_non_polity(raw["Q171"])
    )
    df["polity_score"] = clean_missing_polity(raw["polity"]).astype(pd.Int16Dtype())
    df["country"] = convert_variables_category_metadata_labels(
        clean_missing_non_polity(raw["C_COW_NUM"]), metadata.value_labels()["C_COW_NU"]
    )
    return df


# HELPER FUNCTIONS
def clean_missing_non_polity(series):
    return series.replace([-9], pd.NA)


def clean_missing_polity(series):
    return series.replace([-9999], pd.NA)


def convert_variables_category_metadata_labels(series, labels_dict):
    sr = series.astype(pd.Int16Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(labels_dict)


def convert_religious_denomination_category(series):
    sr = series.replace([1, 2, 3, 8], 1)
    sr = sr.replace([4], 2)
    sr = sr.replace([5], 3)
    sr = sr.replace([6], 4)
    sr = sr.replace([7], 5)
    sr = sr.replace([9], 6)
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
    sr = series.replace([1, 2, 3, 4, 5], 1)
    sr = sr.replace([6, 7], 2)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {1: "Yes", 2: "No"},
    )


def convert_actively_religious_category(series):
    sr = series.replace([1, 2], 1)
    sr = sr.replace([3, 4, 5, 6, 7], 2)
    sr = sr.astype(pd.Int8Dtype()).astype(pd.CategoricalDtype())
    return sr.cat.rename_categories(
        {1: "Yes", 2: "No"},
    )
