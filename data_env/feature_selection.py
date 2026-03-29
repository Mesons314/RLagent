from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold


def remove_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.95,
    target_column: Optional[str] = None,
) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if target_column and target_column in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=[target_column])
    if numeric_df.shape[1] <= 1:
        return df.copy()

    corr = numeric_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop, errors="ignore")


def variance_threshold_selection(
    df: pd.DataFrame,
    threshold: float = 0.0,
    target_column: Optional[str] = None,
) -> pd.DataFrame:
    updated = df.copy()
    target = None
    if target_column and target_column in updated.columns:
        target = updated[target_column]
        updated = updated.drop(columns=[target_column])

    numeric = updated.select_dtypes(include=[np.number])
    non_numeric = updated.drop(columns=numeric.columns, errors="ignore")
    if numeric.empty:
        return df.copy()

    selector = VarianceThreshold(threshold=threshold)
    selected = selector.fit_transform(numeric.fillna(0.0))
    selected_columns = numeric.columns[selector.get_support(indices=True)]
    result = pd.DataFrame(selected, columns=selected_columns, index=updated.index)
    result = pd.concat([result, non_numeric], axis=1)

    if target is not None:
        result[target_column] = target
    return result


def select_top_k_by_importance(
    df: pd.DataFrame,
    target_column: str,
    k: int = 5,
) -> pd.DataFrame:
    if target_column not in df.columns:
        return df.copy()

    target = df[target_column]
    features = df.drop(columns=[target_column])
    encoded = pd.get_dummies(features, dummy_na=True)
    if encoded.empty:
        return df[[target_column]].copy()

    encoded = encoded.fillna(0.0)
    is_classification = target.nunique(dropna=True) <= max(2, min(20, len(target) // 5))
    model = (
        RandomForestClassifier(n_estimators=50, random_state=42)
        if is_classification
        else RandomForestRegressor(n_estimators=50, random_state=42)
    )
    model.fit(encoded, target)

    importances = pd.Series(model.feature_importances_, index=encoded.columns)
    top_columns = importances.nlargest(min(k, len(importances))).index.tolist()
    selected = encoded[top_columns].copy()
    selected[target_column] = target.values
    return selected
