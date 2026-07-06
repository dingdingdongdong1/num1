from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.envs.spectrum_env import MultiCellSpectrumEnv, dbm_to_watt


@dataclass
class SafetyShieldConfig:
    max_passes: int = 2
    violation_weight: float = 100.0
    rate_weight: float = 1.0
    switching_weight: float = 0.05
    candidate_limit: int | None = None
    repair_only_violating: bool = False
    early_stop_no_violations: bool = False


def repair_actions(
    env: MultiCellSpectrumEnv,
    proposed_actions: np.ndarray,
    config: SafetyShieldConfig | None = None,
) -> np.ndarray:
    """Project channel actions through a simple interference safety shield.

    The shield is intentionally lightweight: it keeps the learned policy's
    proposal unless a one-cell channel change reduces the estimated interference
    violation score under the current environment state.
    """
    cfg = config or SafetyShieldConfig()
    actions = np.asarray(proposed_actions, dtype=int).copy()
    threshold = dbm_to_watt(env.config.interference_threshold_dbm)

    for _ in range(cfg.max_passes):
        changed = False
        order, has_violations = _repair_order(env, actions, threshold, cfg)
        if cfg.early_stop_no_violations and not has_violations:
            break
        for cell_idx in order:
            best_channel = int(actions[cell_idx])
            best_tuple = _candidate_tuple(
                env, actions, threshold, cfg, best_channel, best_channel
            )
            for channel in _candidate_channels(env, actions, int(cell_idx), cfg):
                candidate = actions.copy()
                candidate[cell_idx] = channel
                candidate_tuple = _candidate_tuple(
                    env,
                    candidate,
                    threshold,
                    cfg,
                    int(actions[cell_idx]),
                    channel,
                )
                if candidate_tuple > best_tuple:
                    best_tuple = candidate_tuple
                    best_channel = channel
            if best_channel != actions[cell_idx]:
                actions[cell_idx] = best_channel
                changed = True
        if not changed:
            break
    return actions


def _repair_order(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    threshold_watt: float,
    config: SafetyShieldConfig,
) -> tuple[np.ndarray, bool]:
    estimate = env.estimate_rates_for_actions(actions)
    violating = estimate["interference_watt"] > threshold_watt
    loads = env.queues_bits.sum(axis=1)
    priority = np.column_stack((~violating, -loads, np.arange(env.num_agents)))
    order = np.lexsort((priority[:, 2], priority[:, 1], priority[:, 0]))
    if config.repair_only_violating and np.any(violating):
        order = np.asarray([idx for idx in order if violating[int(idx)]], dtype=int)
    return order, bool(np.any(violating))


def _candidate_channels(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    cell_idx: int,
    config: SafetyShieldConfig,
) -> list[int]:
    channels = list(range(env.action_size))
    if config.candidate_limit is None or config.candidate_limit <= 0:
        return channels
    if config.candidate_limit >= env.action_size:
        return channels

    original = int(actions[cell_idx])
    occupancy = np.bincount(actions, minlength=env.action_size)
    ranked = sorted(
        channels,
        key=lambda channel: (
            0 if channel == original else 1,
            int(occupancy[channel]),
            int(channel),
        ),
    )
    return ranked[: config.candidate_limit]


def _candidate_tuple(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    threshold_watt: float,
    config: SafetyShieldConfig,
    original_channel: int,
    candidate_channel: int,
) -> tuple[float, int, float, float, int]:
    estimate = env.estimate_rates_for_actions(actions)
    violation_rate = float(np.mean(estimate["interference_watt"] > threshold_watt))
    sum_rate_mbps = float(estimate["sum_rate_mbps"])
    switch_cost = 0.0 if candidate_channel == original_channel else 1.0
    score = (
        config.rate_weight * sum_rate_mbps
        - config.violation_weight * violation_rate
        - config.switching_weight * switch_cost
    )
    keep_original = int(candidate_channel == original_channel)
    return (
        score,
        keep_original,
        -violation_rate,
        sum_rate_mbps,
        -int(candidate_channel),
    )


def _shield_score(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    threshold_watt: float,
    config: SafetyShieldConfig,
) -> float:
    estimate = env.estimate_rates_for_actions(actions)
    violation_rate = float(np.mean(estimate["interference_watt"] > threshold_watt))
    return (
        config.rate_weight * float(estimate["sum_rate_mbps"])
        - config.violation_weight * violation_rate
    )
