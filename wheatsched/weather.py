"""Extraction of the ten 120-day winter seasons."""
import numpy as np
import pandas as pd
from . import config as C


def load_seasons():
    """Return dict of arrays (10 x 120): rain, eto, tmin, tmax."""
    df = pd.read_csv(C.DATA_FILE, sep=r"\s+")
    df["date"] = pd.to_datetime(df[["Year", "Month", "Day"]].rename(columns=str.lower))
    cols = {"rain": "Precipitation", "eto": "ReferenceET",
            "tmin": "MinTemp", "tmax": "MaxTemp"}
    out = {k: [] for k in cols}
    for year in C.YEARS:
        start = df.index[df["date"] == pd.Timestamp(year, C.SOW_MONTH, C.SOW_DAY)][0]
        season = df.iloc[start:start + C.N_DAYS]
        assert len(season) == C.N_DAYS, f"incomplete season {year}"
        for k, col in cols.items():
            out[k].append(season[col].to_numpy(float))
    return {k: np.array(v) for k, v in out.items()}


def mean_season(seasons, index=None):
    """Day-by-day mean over the selected seasons: (rain, eto)."""
    idx = slice(None) if index is None else index
    return seasons["rain"][idx].mean(axis=0), seasons["eto"][idx].mean(axis=0)
