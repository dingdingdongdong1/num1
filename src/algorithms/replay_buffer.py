from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np


@dataclass
class ReplayBatch:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.storage: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=capacity
        )
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.storage)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        self.storage.append((observation, action, reward, next_observation, done))

    def sample(self, batch_size: int) -> ReplayBatch:
        if batch_size > len(self.storage):
            raise ValueError("batch_size is larger than replay buffer")
        indices = self.rng.choice(len(self.storage), size=batch_size, replace=False)
        rows = [self.storage[int(index)] for index in indices]
        observations, actions, rewards, next_observations, dones = zip(*rows)
        return ReplayBatch(
            observations=np.asarray(observations, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            next_observations=np.asarray(next_observations, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
        )
