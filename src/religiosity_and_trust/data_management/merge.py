def merge_datasets(wvs, pew):
    merged = wvs.merge(pew, on="country", how="inner")
    return merged
