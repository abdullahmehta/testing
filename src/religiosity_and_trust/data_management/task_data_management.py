"""Tasks for cleaning and merging the data sets."""

from pathlib import Path

import pandas as pd

from religiosity_and_trust.config import BLD, SRC
from religiosity_and_trust.data_management.cleaning_pew import (
    clean_pew_data,
)
from religiosity_and_trust.data_management.cleaning_wvs import (
    clean_wvs_data,
)
from religiosity_and_trust.data_management.merge import (
    merge_datasets,
)


def task_clean_wvs_data(
    script: Path = SRC / "data_management" / "cleaning_wvs.py",
    data: Path = SRC / "data" / "WVS_Cross-National_Wave_7_stata_v6_0.dta",
    produces=BLD / "data" / "cleaned_wvs_data.pickle",
):
    """Clean the wvs data set."""
    df = pd.read_stata(data, convert_categoricals=False)
    metadata = pd.io.stata.StataReader(data)
    cleaned = clean_wvs_data(df, metadata)
    cleaned.to_pickle(produces)


def task_clean_pew_data(
    script: Path = SRC / "data_management" / "cleaning_pew.py",
    data: Path = SRC / "data" / "pew_data.csv",
    produces=BLD / "data" / "cleaned_pew_data.pickle",
):
    """Clean the pew data set."""
    df = pd.read_csv(data)
    cleaned = clean_pew_data(df)
    cleaned.to_pickle(produces)


def task_merge_datasets(
    script: Path = SRC / "data_management" / "merge.py",
    wvs_data: Path = BLD / "data" / "cleaned_wvs_data.pickle",
    pew_data: Path = BLD / "data" / "cleaned_pew_data.pickle",
    produces=BLD / "data" / "merged_data.pickle",
):
    """Merge the cleaned wvs and pew data sets."""
    wvs = pd.read_pickle(wvs_data)
    pew = pd.read_pickle(pew_data)
    merged = merge_datasets(wvs, pew)
    merged.to_pickle(produces)
