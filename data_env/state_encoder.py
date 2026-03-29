from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_numeric_variance(series: pd.Series) -> float:
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    return float(non_null.var(ddof=0))


def _outlier_ratio(series: pd.Series, threshold: float = 3.0) -> float:
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    std = non_null.std(ddof=0)
    if np.isclose(std, 0.0):
        return 0.0
    zscores = ((non_null - non_null.mean()) / std).abs()
    return float((zscores > threshold).mean())


def encode_dataset_state(df: pd.DataFrame, max_columns: int) -> np.ndarray:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [col for col in df.columns if col not in num_cols]

    missing_rates = df.isnull().mean().astype(float).tolist()[:max_columns]
    variances = [
        _safe_numeric_variance(df[col]) if col in num_cols else 0.0 for col in df.columns[:max_columns]
    ]
    outlier_ratios = [
        _outlier_ratio(df[col]) if col in num_cols else 0.0 for col in df.columns[:max_columns]
    ]

    while len(missing_rates) < max_columns:
        missing_rates.append(0.0)
    while len(variances) < max_columns:
        variances.append(0.0)
    while len(outlier_ratios) < max_columns:
        outlier_ratios.append(0.0)

    duplicate_ratio = float(df.duplicated().mean()) if len(df) else 0.0
    summary = [
        float(len(df)),
        float(df.shape[1]),
        float(len(num_cols)),
        float(len(cat_cols)),
        duplicate_ratio,
    ]

    state = np.array(summary + missing_rates + variances + outlier_ratios, dtype=np.float32)
    return state
