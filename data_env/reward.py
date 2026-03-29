from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def compute_quality_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0

    completeness = 1.0 - float(df.isnull().mean().mean())
    uniqueness = 1.0 - float(df.duplicated().mean())

    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        variance_score = 0.0
    else:
        normalized = numeric.fillna(0.0).var(ddof=0)
        variance_score = float(np.tanh(normalized.mean()))

    return float((completeness + uniqueness + variance_score) / 3.0)


def evaluate_model_score(
    df: pd.DataFrame,
    target_column: Optional[str],
    random_state: int = 42,
) -> float:
    if target_column is None or target_column not in df.columns or df.shape[0] < 10:
        return 0.0

    clean_df = df.dropna(subset=[target_column]).copy()
    if clean_df.empty or clean_df[target_column].nunique() < 2:
        return 0.0

    X = clean_df.drop(columns=[target_column])
    y = clean_df[target_column]
    if X.empty:
        return 0.0

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ],
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=random_state,
            stratify=y if y.nunique() > 1 else None,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return float(accuracy_score(y_test, preds))
    except Exception:
        return 0.0


def compute_reward(
    previous_df: pd.DataFrame,
    current_df: pd.DataFrame,
    mode: str = "model",
    target_column: Optional[str] = None,
) -> float:
    if mode == "quality":
        return compute_quality_score(current_df) - compute_quality_score(previous_df)

    previous_score = evaluate_model_score(previous_df, target_column=target_column)
    current_score = evaluate_model_score(current_df, target_column=target_column)
    return current_score - previous_score
