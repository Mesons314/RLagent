from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .actions import Action, ActionType, build_action_space
from .feature_selection import (
    remove_correlated_features,
    select_top_k_by_importance,
    variance_threshold_selection,
)
from .preprocessing import (
    fill_missing_mean,
    fill_missing_median,
    one_hot_encode,
    remove_outliers_zscore,
    standard_scale,
)
from .reward import compute_reward
from .state_encoder import encode_dataset_state
from .utils import infer_target_column, inject_missing_values, inject_outliers


@dataclass
class SimpleDiscreteSpace:
    n: int

    def sample(self, rng) -> int:
        return int(rng.integers(0, self.n))


class DataCleaningEnv:
    def __init__(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        reward_mode: str = "model",
        max_steps: int = 10,
        max_columns: int = 10,
        inject_noise: bool = True,
        random_state: int = 42,
    ) -> None:
        self.original_df = df.copy()
        self.target_column = infer_target_column(df, target_column)
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.max_columns = max_columns
        self.inject_noise = inject_noise
        self.random_state = random_state

        self.action_map = build_action_space(max_columns=max_columns)
        self.action_space = SimpleDiscreteSpace(len(self.action_map))

        self.current_df = self.original_df.copy()
        self.action_history: List[Action] = []
        self.current_step = 0

    def reset(self) -> "tuple":
        self.current_df = self.original_df.copy()
        if self.inject_noise:
            self.current_df = inject_missing_values(
                self.current_df,
                fraction=0.05,
                random_state=self.random_state + 1,
                exclude_column=self.target_column,
            )
            self.current_df = inject_outliers(
                self.current_df,
                fraction=0.02,
                random_state=self.random_state + 2,
                exclude_column=self.target_column,
            )

        self.action_history = []
        self.current_step = 0
        return self.get_state()

    def get_state(self):
        return encode_dataset_state(self.current_df, max_columns=self.max_columns)

    def step(self, action: int | Action):
        previous_df = self.current_df.copy()
        resolved_action = self._resolve_action(action)
        action_type, column_index = resolved_action

        done = False
        info: Dict[str, object] = {
            "action": (action_type.name, column_index),
            "history": list(self.action_history),
        }

        if action_type == ActionType.STOP:
            done = True
        else:
            self.current_df = self._apply_action(action_type, column_index)

        self.current_step += 1
        self.action_history.append(resolved_action)

        reward = compute_reward(
            previous_df=previous_df,
            current_df=self.current_df,
            mode=self.reward_mode,
            target_column=self.target_column,
        )

        if self.current_step >= self.max_steps:
            done = True

        info["history"] = [(item[0].name, item[1]) for item in self.action_history]
        info["num_rows"] = int(len(self.current_df))
        info["num_columns"] = int(self.current_df.shape[1])

        return self.get_state(), float(reward), done, info

    def _resolve_action(self, action: int | Action) -> Action:
        if isinstance(action, int):
            return self.action_map[action]
        return action

    def _index_to_column(self, column_index: Optional[int]) -> Optional[str]:
        if column_index is None or column_index < 0 or column_index >= len(self.current_df.columns):
            return None
        return self.current_df.columns[column_index]

    def _apply_action(self, action_type: ActionType, column_index: Optional[int]) -> pd.DataFrame:
        updated = self.current_df.copy()
        column_name = self._index_to_column(column_index)

        if action_type == ActionType.FILL_MEAN and column_name:
            return fill_missing_mean(updated, column_name)
        if action_type == ActionType.FILL_MEDIAN and column_name:
            return fill_missing_median(updated, column_name)
        if action_type == ActionType.DROP_COLUMN and column_name and column_name != self.target_column:
            return updated.drop(columns=[column_name], errors="ignore")
        if action_type == ActionType.REMOVE_OUTLIERS and column_name:
            return remove_outliers_zscore(updated, column_name)
        if action_type == ActionType.ONE_HOT_ENCODE and column_name and column_name != self.target_column:
            return one_hot_encode(updated, column_name)
        if action_type == ActionType.STANDARD_SCALE and column_name:
            return standard_scale(updated, column_name)
        if action_type == ActionType.FEATURE_SELECTION_TOP_K:
            reduced = remove_correlated_features(updated, target_column=self.target_column)
            reduced = variance_threshold_selection(reduced, threshold=0.0, target_column=self.target_column)
            if self.target_column:
                feature_count = max(1, min(5, reduced.shape[1] - 1))
                return select_top_k_by_importance(reduced, self.target_column, k=feature_count)
            return reduced
        return updated
