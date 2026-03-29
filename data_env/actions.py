from __future__ import annotations

from enum import IntEnum
from typing import List, Optional, Tuple


class ActionType(IntEnum):
    FILL_MEAN = 0
    FILL_MEDIAN = 1
    DROP_COLUMN = 2
    REMOVE_OUTLIERS = 3
    ONE_HOT_ENCODE = 4
    STANDARD_SCALE = 5
    FEATURE_SELECTION_TOP_K = 6
    STOP = 7


Action = Tuple[ActionType, Optional[int]]


def build_action_space(max_columns: int) -> List[Action]:
    actions: List[Action] = []
    per_column_actions = (
        ActionType.FILL_MEAN,
        ActionType.FILL_MEDIAN,
        ActionType.DROP_COLUMN,
        ActionType.REMOVE_OUTLIERS,
        ActionType.ONE_HOT_ENCODE,
        ActionType.STANDARD_SCALE,
    )

    for action_type in per_column_actions:
        for column_index in range(max_columns):
            actions.append((action_type, column_index))

    actions.append((ActionType.FEATURE_SELECTION_TOP_K, None))
    actions.append((ActionType.STOP, None))
    return actions
