def merge_datasets(wvs, pew):
    merged = wvs.merge(pew, on="country", how="left")
    return merged
