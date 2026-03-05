"""Functions to merge the cleaned WVS and Pew datasets."""

import pandas as pd


def merge_datasets(wvs: pd.DataFrame, pew: pd.DataFrame) -> pd.DataFrame:
    """Merges the cleaned WVS and Pew datasets on the country column.

    Args:
        wvs (pd.DataFrame): The cleaned WVS dataset.
        pew (pd.DataFrame): The cleaned Pew dataset.

    Returns:
        pd.DataFrame: The merged dataset.

    """
    merged = wvs.merge(pew, on="country", how="left")
    return merged
