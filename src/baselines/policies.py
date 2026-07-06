from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from src.envs import MultiCellSpectrumEnv


class BasePolicy:
    name = "base"

    def reset(self) -> None:
        return None

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(BasePolicy):
    name = "random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        return self.rng.integers(0, env.action_size, size=env.num_agents)


@dataclass
class StaticReusePolicy(BasePolicy):
    name: str = "static_reuse"

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        return np.arange(env.num_agents, dtype=int) % env.action_size


class GreedySinrPolicy(BasePolicy):
    name = "greedy_sinr"

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        actions = np.asarray(observation["last_channels"], dtype=int).copy()
        loads = np.asarray(observation["cell_loads_bits"], dtype=float)
        update_order = np.argsort(-loads)

        for cell_idx in update_order:
            best_channel = int(actions[cell_idx])
            best_score = -np.inf
            for channel in range(env.action_size):
                candidate = actions.copy()
                candidate[cell_idx] = channel
                estimate = env.estimate_rates_for_actions(candidate)
                rates_bps = estimate["rates_bps"]
                score = float(np.sum(rates_bps) / 1e6)
                if score > best_score:
                    best_score = score
                    best_channel = channel
            actions[cell_idx] = best_channel

        return actions


class DSaturColoringPolicy(BasePolicy):
    name = "dsatur_coloring"

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        potential = np.asarray(
            observation.get("potential_interference_graph"), dtype=float
        )
        if potential.shape != (env.num_agents, env.num_agents):
            potential = env.estimate_interference_potential_graph()
        conflicts = _conflict_graph(potential, env.action_size)
        return _dsatur_color(conflicts, env.action_size, env)


class InterferenceLocalSearchPolicy(BasePolicy):
    name = "interference_local_search"

    def __init__(
        self,
        max_passes: int = 2,
        violation_weight: float = 100.0,
        initial_strategy: str = "last",
        seed: Optional[int] = None,
    ) -> None:
        self.max_passes = max_passes
        self.violation_weight = violation_weight
        self.initial_strategy = initial_strategy
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Dict[str, Any], env: MultiCellSpectrumEnv) -> np.ndarray:
        initial_actions = initial_actions_for_strategy(
            self.initial_strategy, observation, env, self.rng
        )
        return refine_interference_local_search(
            env,
            observation,
            initial_actions,
            max_passes=self.max_passes,
            violation_weight=self.violation_weight,
        )[0]


def _conflict_graph(potential: np.ndarray, num_channels: int) -> np.ndarray:
    symmetric = np.maximum(potential, potential.T)
    positive = symmetric[symmetric > 0.0]
    conflicts = np.zeros_like(symmetric, dtype=bool)
    if positive.size == 0:
        return conflicts
    quantile = max(0.0, min(0.9, 1.0 - 1.0 / max(num_channels, 1)))
    threshold = float(np.quantile(positive, quantile))
    conflicts = symmetric >= threshold
    np.fill_diagonal(conflicts, False)
    return conflicts


def _dsatur_color(
    conflicts: np.ndarray,
    num_channels: int,
    env: MultiCellSpectrumEnv,
) -> np.ndarray:
    n_nodes = conflicts.shape[0]
    colors = np.full(n_nodes, -1, dtype=int)
    degrees = conflicts.sum(axis=1)
    loads = env.queues_bits.sum(axis=1)

    while np.any(colors < 0):
        uncolored = np.flatnonzero(colors < 0)
        saturation = []
        for node in uncolored:
            neighbor_colors = {
                int(colors[neighbor])
                for neighbor in np.flatnonzero(conflicts[node])
                if colors[neighbor] >= 0
            }
            saturation.append((len(neighbor_colors), degrees[node], loads[node], -node))
        best_index = max(range(len(saturation)), key=lambda idx: saturation[idx])
        node = int(uncolored[best_index])

        best_color = 0
        best_tuple = None
        used_by_neighbors = {
            int(colors[neighbor])
            for neighbor in np.flatnonzero(conflicts[node])
            if colors[neighbor] >= 0
        }
        for color in range(num_channels):
            trial = colors.copy()
            trial[node] = color
            unassigned = trial < 0
            if np.any(unassigned):
                trial[unassigned] = np.arange(np.sum(unassigned)) % num_channels
            estimate = env.estimate_rates_for_actions(trial)
            conflict_penalty = int(color in used_by_neighbors)
            candidate_tuple = (
                -conflict_penalty,
                float(estimate["sum_rate_mbps"]),
                -color,
            )
            if best_tuple is None or candidate_tuple > best_tuple:
                best_tuple = candidate_tuple
                best_color = color
        colors[node] = best_color
    return colors


def _local_search_tuple(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    threshold_watt: float,
    violation_weight: float,
    original_channel: int,
    candidate_channel: int,
) -> tuple[float, int, float, int]:
    estimate = env.estimate_rates_for_actions(actions)
    violation_rate = float(np.mean(estimate["interference_watt"] > threshold_watt))
    score = float(estimate["sum_rate_mbps"]) - violation_weight * violation_rate
    keep_original = int(candidate_channel == original_channel)
    return score, keep_original, -violation_rate, -candidate_channel


def initial_actions_for_strategy(
    strategy: str,
    observation: Dict[str, Any],
    env: MultiCellSpectrumEnv,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    normalized = strategy.strip().lower()
    if normalized in {"last", "previous", "last_channels"}:
        return np.asarray(observation["last_channels"], dtype=int).copy()
    if normalized in {"greedy", "greedy_sinr"}:
        return GreedySinrPolicy().act(observation, env)
    if normalized == "random":
        generator = rng or np.random.default_rng()
        return generator.integers(0, env.action_size, size=env.num_agents, dtype=int)
    raise ValueError(
        "initial_strategy must be one of last, greedy_sinr, or random"
    )


def refine_interference_local_search(
    env: MultiCellSpectrumEnv,
    observation: Dict[str, Any],
    initial_actions: np.ndarray,
    max_passes: int = 2,
    violation_weight: float = 100.0,
) -> tuple[np.ndarray, Dict[str, float]]:
    actions = np.asarray(initial_actions, dtype=int).copy()
    threshold = env.config.interference_threshold_dbm
    threshold_watt = 1e-3 * 10 ** (threshold / 10.0)
    order = np.argsort(-np.asarray(observation["cell_loads_bits"], dtype=float))
    replacements = 0
    passes_used = 0
    for pass_idx in range(max_passes):
        changed = False
        passes_used = pass_idx + 1
        for cell_idx in order:
            original = int(actions[cell_idx])
            best_channel = original
            best_tuple = _local_search_tuple(
                env, actions, threshold_watt, violation_weight, original, original
            )
            for channel in range(env.action_size):
                candidate = actions.copy()
                candidate[cell_idx] = channel
                candidate_tuple = _local_search_tuple(
                    env,
                    candidate,
                    threshold_watt,
                    violation_weight,
                    original,
                    channel,
                )
                if candidate_tuple > best_tuple:
                    best_tuple = candidate_tuple
                    best_channel = channel
            if best_channel != original:
                actions[cell_idx] = best_channel
                changed = True
                replacements += 1
        if not changed:
            break
    diagnostics = {
        "local_search_replacements": float(replacements),
        "local_search_passes_used": float(passes_used),
        "local_search_change_rate": float(
            np.mean(actions != np.asarray(initial_actions, dtype=int))
        ),
    }
    return actions, diagnostics


def make_policy(name: str, seed: Optional[int] = None) -> BasePolicy:
    normalized = name.strip().lower()
    if normalized == "random":
        return RandomPolicy(seed=seed)
    if normalized in {"static", "static_reuse"}:
        return StaticReusePolicy()
    if normalized in {"greedy", "greedy_sinr"}:
        return GreedySinrPolicy()
    if normalized in {"dsatur", "dsatur_coloring", "graph_coloring"}:
        return DSaturColoringPolicy()
    if normalized in {"local_search", "interference_local_search"}:
        return InterferenceLocalSearchPolicy()
    if normalized in {"random_init_local_search", "local_search_random_init"}:
        return InterferenceLocalSearchPolicy(initial_strategy="random", seed=seed)
    if normalized in {"greedy_init_local_search", "local_search_greedy_init"}:
        return InterferenceLocalSearchPolicy(initial_strategy="greedy_sinr", seed=seed)
    raise ValueError(f"unknown policy: {name}")
