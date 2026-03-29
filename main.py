from __future__ import annotations

import numpy as np
import pandas as pd

from data_env.env import DataCleaningEnv
from train.train import run_random_agent


def build_synthetic_dataset(num_rows: int = 200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    age = rng.integers(18, 70, size=num_rows)
    income = rng.normal(60000, 15000, size=num_rows)
    score = rng.normal(0.0, 1.0, size=num_rows)
    city = rng.choice(["NY", "SF", "LA"], size=num_rows, p=[0.4, 0.3, 0.3])
    segment = rng.choice(["A", "B", "C"], size=num_rows)

    target = ((income > 62000).astype(int) ^ (city == "SF").astype(int)).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "income": income,
            "score": score,
            "city": city,
            "segment": segment,
            "target": target,
        }
    )


def main() -> None:
    df = build_synthetic_dataset()
    env = DataCleaningEnv(
        df=df,
        target_column="target",
        reward_mode="model",
        max_steps=8,
        max_columns=8,
        inject_noise=True,
        random_state=42,
    )

    logs = run_random_agent(env, episodes=3, seed=123)
    for log in logs:
        print(f"Episode {log['episode']}")
        print(f"Actions: {log['actions']}")
        print(f"Rewards: {log['rewards']}")
        print(f"Total Reward: {log['total_reward']:.4f}")
        print("-" * 40)


if __name__ == "__main__":
    main()
