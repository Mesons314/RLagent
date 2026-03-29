from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fill_missing_mean(df: pd.DataFrame, col: str) -> pd.DataFrame:
    updated = df.copy()
    if col in updated.columns and pd.api.types.is_numeric_dtype(updated[col]):
        updated[col] = updated[col].fillna(updated[col].mean())
    return updated


def fill_missing_median(df: pd.DataFrame, col: str) -> pd.DataFrame:
    updated = df.copy()
    if col in updated.columns and pd.api.types.is_numeric_dtype(updated[col]):
        updated[col] = updated[col].fillna(updated[col].median())
    return updated


def remove_outliers_zscore(df: pd.DataFrame, col: str, threshold: float = 3.0) -> pd.DataFrame:
    updated = df.copy()
    if col not in updated.columns or not pd.api.types.is_numeric_dtype(updated[col]):
        return updated

    series = updated[col]
    non_null = series.dropna()
    if non_null.empty or np.isclose(non_null.std(ddof=0), 0.0):
        return updated

    zscores = ((series - non_null.mean()) / non_null.std(ddof=0)).abs()
    mask = zscores <= threshold
    mask = mask.fillna(True)
    return updated.loc[mask].reset_index(drop=True)


def one_hot_encode(df: pd.DataFrame, col: str) -> pd.DataFrame:
    updated = df.copy()
    if col not in updated.columns:
        return updated
    return pd.get_dummies(updated, columns=[col], dummy_na=True)


def standard_scale(df: pd.DataFrame, col: str) -> pd.DataFrame:
    updated = df.copy()
    if col not in updated.columns or not pd.api.types.is_numeric_dtype(updated[col]):
        return updated

    series = updated[[col]].astype(float)
    filled = series.fillna(series.mean())
    scaler = StandardScaler()
    updated[col] = scaler.fit_transform(filled).ravel()
    return updated
