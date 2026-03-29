from __future__ import annotations

from typing import List

import numpy as np

from data_env.env import DataCleaningEnv


def run_random_agent(env: DataCleaningEnv, episodes: int = 3, seed: int = 42) -> List[dict]:
    rng = np.random.default_rng(seed)
    episode_logs: List[dict] = []

    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        actions = []
        rewards = []

        while not done:
            action = env.action_space.sample(rng)
            state, reward, done, info = env.step(action)
            total_reward += reward
            actions.append(info["action"])
            rewards.append(reward)

        episode_logs.append(
            {
                "episode": episode,
                "final_state_shape": tuple(state.shape),
                "actions": actions,
                "rewards": rewards,
                "total_reward": total_reward,
            }
        )

    return episode_logs
