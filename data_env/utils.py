from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def infer_target_column(df: pd.DataFrame, target_column: Optional[str] = None) -> Optional[str]:
    if target_column and target_column in df.columns:
        return target_column
    if "target" in df.columns:
        return "target"
    return df.columns[-1] if len(df.columns) > 0 else None


def inject_missing_values(
    df: pd.DataFrame,
    fraction: float = 0.05,
    random_state: int = 42,
    exclude_column: Optional[str] = None,
) -> pd.DataFrame:
    updated = df.copy()
    rng = np.random.default_rng(random_state)
    candidate_cols = [col for col in updated.columns if col != exclude_column]
    if not candidate_cols or updated.empty or fraction <= 0:
        return updated

    total_cells = len(updated) * len(candidate_cols)
    num_missing = max(1, int(total_cells * fraction))

    for _ in range(num_missing):
        row_idx = int(rng.integers(0, len(updated)))
        col = candidate_cols[int(rng.integers(0, len(candidate_cols)))]
        updated.at[updated.index[row_idx], col] = np.nan
    return updated


def inject_outliers(
    df: pd.DataFrame,
    fraction: float = 0.02,
    magnitude: float = 8.0,
    random_state: int = 42,
    exclude_column: Optional[str] = None,
) -> pd.DataFrame:
    updated = df.copy()
    rng = np.random.default_rng(random_state)
    numeric_cols = [
        col
        for col in updated.select_dtypes(include=[np.number]).columns.tolist()
        if col != exclude_column
    ]
    if not numeric_cols or updated.empty or fraction <= 0:
        return updated

    num_points = max(1, int(len(updated) * len(numeric_cols) * fraction))
    for _ in range(num_points):
        row_idx = int(rng.integers(0, len(updated)))
        col = numeric_cols[int(rng.integers(0, len(numeric_cols)))]
        series = updated[col].dropna()
        if series.empty:
            continue
        std = series.std(ddof=0)
        if np.isclose(std, 0.0):
            std = 1.0
        updated.at[updated.index[row_idx], col] = float(series.mean() + magnitude * std)
    return updated
