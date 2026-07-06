from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


def dbm_to_watt(dbm: float) -> float:
    return 1e-3 * 10 ** (dbm / 10.0)


def watt_to_dbm(watt: float) -> float:
    return 10.0 * np.log10(max(watt, 1e-30) / 1e-3)


def jain_index(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    denom = values.size * np.sum(values**2)
    if denom <= 0:
        return 1.0
    return float(np.sum(values) ** 2 / denom)


@dataclass
class SpectrumEnvConfig:
    num_cells: int = 7
    users_per_cell: int = 5
    num_channels: int = 4
    episode_length: int = 100
    area_size_m: float = 1000.0
    user_radius_m: float = 130.0
    bandwidth_hz: float = 1_000_000.0
    slot_duration_s: float = 0.01
    tx_power_dbm: float = 30.0
    noise_power_dbm: float = -104.0
    interference_threshold_dbm: float = -92.0
    min_qos_rate_bps: float = 1_000_000.0
    packet_size_bits: int = 12_000
    arrival_packets_lambda: float = 6.0
    path_loss_reference_db: float = 30.0
    path_loss_exponent: float = 3.5
    shadowing_std_db: float = 4.0
    initial_queue_packets_lambda: float = 8.0
    fairness_weight: float = 1.0
    interference_penalty: float = 4.0
    qos_penalty: float = 2.0
    switching_penalty: float = 0.2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultiCellSpectrumEnv:
    """A small multi-cell spectrum sharing simulator.

    Agents are cells/base stations. In the MVP each agent chooses one channel
    per slot. Each cell serves the user with the largest queue. Co-channel
    cells interfere with each other.
    """

    def __init__(
        self,
        config: Optional[SpectrumEnvConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config or SpectrumEnvConfig()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.t = 0
        self.base_station_positions = np.empty((0, 2), dtype=float)
        self.user_positions = np.empty((0, 0, 2), dtype=float)
        self.large_scale_gains = np.empty((0, 0, 0), dtype=float)
        self.queues_bits = np.empty((0, 0), dtype=float)
        self.last_actions = np.empty((0,), dtype=int)
        self.cumulative_served_bits = np.empty((0, 0), dtype=float)
        self.current_graph = np.empty((0, 0), dtype=float)
        self.reset(seed=seed)

    @property
    def num_agents(self) -> int:
        return self.config.num_cells

    @property
    def action_size(self) -> int:
        return self.config.num_channels

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.seed = seed

        cfg = self.config
        self.t = 0
        self.base_station_positions = self._place_base_stations()
        self.user_positions = self._place_users()
        self.large_scale_gains = self._compute_large_scale_gains()
        self.queues_bits = (
            self.rng.poisson(
                cfg.initial_queue_packets_lambda,
                size=(cfg.num_cells, cfg.users_per_cell),
            )
            * cfg.packet_size_bits
        ).astype(float)
        self.last_actions = np.arange(cfg.num_cells, dtype=int) % cfg.num_channels
        self.cumulative_served_bits = np.zeros(
            (cfg.num_cells, cfg.users_per_cell), dtype=float
        )
        scheduled_users = self._scheduled_users()
        self.current_graph = self._build_interference_graph(
            self.last_actions, scheduled_users
        )
        return self._observation()

    def step(
        self, actions: np.ndarray
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        cfg = self.config
        actions = np.asarray(actions, dtype=int)
        if actions.shape != (cfg.num_cells,):
            raise ValueError(f"actions must have shape ({cfg.num_cells},)")
        if np.any(actions < 0) or np.any(actions >= cfg.num_channels):
            raise ValueError(f"actions must be in [0, {cfg.num_channels - 1}]")

        previous_actions = self.last_actions.copy()
        arrivals = (
            self.rng.poisson(
                cfg.arrival_packets_lambda,
                size=(cfg.num_cells, cfg.users_per_cell),
            )
            * cfg.packet_size_bits
        )
        self.queues_bits += arrivals

        scheduled_users = self._scheduled_users()
        gains = self._sample_channel_gains()
        rates_bps, sinr, interference_watt = self._rates_for_actions(
            actions, scheduled_users, gains
        )

        served_bits = np.minimum(
            self.queues_bits[np.arange(cfg.num_cells), scheduled_users],
            rates_bps * cfg.slot_duration_s,
        )
        self.queues_bits[np.arange(cfg.num_cells), scheduled_users] -= served_bits
        self.cumulative_served_bits[
            np.arange(cfg.num_cells), scheduled_users
        ] += served_bits

        self.t += 1
        self.last_actions = actions.copy()
        self.current_graph = self._build_interference_graph(actions, scheduled_users)

        active_cells = self.queues_bits.sum(axis=1) > 0
        qos_violations = (rates_bps < cfg.min_qos_rate_bps) & active_cells
        interference_violations = (
            interference_watt > dbm_to_watt(cfg.interference_threshold_dbm)
        )
        switching_rate = float(np.mean(actions != previous_actions))
        sum_rate_mbps = float(np.sum(rates_bps) / 1e6)
        served_mbits = float(np.sum(served_bits) / 1e6)
        fairness = jain_index(self.cumulative_served_bits.sum(axis=1))
        qos_violation_rate = float(np.mean(qos_violations))
        interference_violation_rate = float(np.mean(interference_violations))
        mean_sinr_db = float(np.mean(10.0 * np.log10(np.maximum(sinr, 1e-12))))

        reward = (
            sum_rate_mbps
            + cfg.fairness_weight * fairness
            - cfg.interference_penalty * interference_violation_rate
            - cfg.qos_penalty * qos_violation_rate
            - cfg.switching_penalty * switching_rate
        )

        terminated = self.t >= cfg.episode_length
        truncated = False
        info = {
            "sum_rate_mbps": sum_rate_mbps,
            "served_mbits": served_mbits,
            "queue_backlog_mbits": float(np.sum(self.queues_bits) / 1e6),
            "mean_queue_bits": float(np.mean(self.queues_bits)),
            "jain_fairness": fairness,
            "qos_violation_rate": qos_violation_rate,
            "interference_violation_rate": interference_violation_rate,
            "switching_rate": switching_rate,
            "mean_sinr_db": mean_sinr_db,
            "reward": float(reward),
            "actions": actions.copy(),
            "scheduled_users": scheduled_users.copy(),
        }
        return self._observation(), float(reward), terminated, truncated, info

    def estimate_rates_for_actions(self, actions: np.ndarray) -> Dict[str, Any]:
        actions = np.asarray(actions, dtype=int)
        scheduled_users = self._scheduled_users()
        rates_bps, sinr, interference_watt = self._rates_for_actions(
            actions, scheduled_users, self.large_scale_gains
        )
        return {
            "rates_bps": rates_bps,
            "sum_rate_mbps": float(np.sum(rates_bps) / 1e6),
            "mean_sinr_db": float(np.mean(10.0 * np.log10(np.maximum(sinr, 1e-12)))),
            "interference_watt": interference_watt,
        }

    def estimate_interference_graph_for_actions(
        self, actions: np.ndarray, normalize: bool = True
    ) -> np.ndarray:
        """Estimate the co-channel graph that would result from candidate actions."""
        graph = self._build_interference_graph(actions, self._scheduled_users())
        if not normalize:
            return self._build_raw_interference_graph(actions, self._scheduled_users())
        return graph

    def estimate_interference_potential_graph(self, normalize: bool = True) -> np.ndarray:
        """Estimate pairwise interference if every pair reused the same channel."""
        graph = self._build_raw_interference_graph(None, self._scheduled_users())
        if normalize:
            max_value = float(np.max(graph))
            if max_value > 0:
                graph = graph / max_value
        return graph

    def get_interference_graph(self) -> np.ndarray:
        return self.current_graph.copy()

    def _observation(self) -> Dict[str, Any]:
        cfg = self.config
        channel_occupancy = np.bincount(
            self.last_actions, minlength=cfg.num_channels
        ).astype(float)
        return {
            "time": self.t,
            "base_station_positions_norm": (
                self.base_station_positions / max(cfg.area_size_m, 1.0)
            ).copy(),
            "cell_loads_bits": self.queues_bits.sum(axis=1).copy(),
            "cell_loads_norm": self.queues_bits.sum(axis=1)
            / max(cfg.packet_size_bits * cfg.arrival_packets_lambda, 1.0),
            "last_channels": self.last_actions.copy(),
            "channel_occupancy": channel_occupancy,
            "interference_graph": self.current_graph.copy(),
            "potential_interference_graph": self.estimate_interference_potential_graph(),
        }

    def _place_base_stations(self) -> np.ndarray:
        cfg = self.config
        cols = int(np.ceil(np.sqrt(cfg.num_cells)))
        rows = int(np.ceil(cfg.num_cells / cols))
        xs = np.linspace(0.2 * cfg.area_size_m, 0.8 * cfg.area_size_m, cols)
        ys = np.linspace(0.2 * cfg.area_size_m, 0.8 * cfg.area_size_m, rows)
        positions = []
        for y in ys:
            for x in xs:
                positions.append((x, y))
                if len(positions) == cfg.num_cells:
                    return np.asarray(positions, dtype=float)
        return np.asarray(positions, dtype=float)

    def _place_users(self) -> np.ndarray:
        cfg = self.config
        positions = np.zeros((cfg.num_cells, cfg.users_per_cell, 2), dtype=float)
        for cell_idx, bs_pos in enumerate(self.base_station_positions):
            angles = self.rng.uniform(0.0, 2.0 * np.pi, cfg.users_per_cell)
            radii = cfg.user_radius_m * np.sqrt(
                self.rng.uniform(0.0, 1.0, cfg.users_per_cell)
            )
            offsets = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
            users = bs_pos + offsets
            positions[cell_idx] = np.clip(users, 0.0, cfg.area_size_m)
        return positions

    def _compute_large_scale_gains(self) -> np.ndarray:
        cfg = self.config
        gains = np.zeros((cfg.num_cells, cfg.num_cells, cfg.users_per_cell), dtype=float)
        for bs_idx, bs_pos in enumerate(self.base_station_positions):
            deltas = self.user_positions - bs_pos
            distances = np.linalg.norm(deltas, axis=2)
            distances = np.maximum(distances, 1.0)
            path_loss_db = (
                cfg.path_loss_reference_db
                + 10.0 * cfg.path_loss_exponent * np.log10(distances)
            )
            shadowing_db = self.rng.normal(
                0.0, cfg.shadowing_std_db, size=distances.shape
            )
            gains[bs_idx] = 10.0 ** (-(path_loss_db + shadowing_db) / 10.0)
        return gains

    def _sample_channel_gains(self) -> np.ndarray:
        fading_power = self.rng.exponential(
            scale=1.0, size=self.large_scale_gains.shape
        )
        return self.large_scale_gains * fading_power

    def _scheduled_users(self) -> np.ndarray:
        return np.argmax(self.queues_bits, axis=1)

    def _rates_for_actions(
        self,
        actions: np.ndarray,
        scheduled_users: np.ndarray,
        gains: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        tx_power_watt = dbm_to_watt(cfg.tx_power_dbm)
        noise_watt = dbm_to_watt(cfg.noise_power_dbm)
        signal = np.zeros(cfg.num_cells, dtype=float)
        interference = np.zeros(cfg.num_cells, dtype=float)

        for receiver_cell in range(cfg.num_cells):
            user_idx = scheduled_users[receiver_cell]
            signal[receiver_cell] = (
                tx_power_watt * gains[receiver_cell, receiver_cell, user_idx]
            )
            same_channel = np.flatnonzero(actions == actions[receiver_cell])
            for interferer_cell in same_channel:
                if interferer_cell == receiver_cell:
                    continue
                interference[receiver_cell] += (
                    tx_power_watt * gains[interferer_cell, receiver_cell, user_idx]
                )

        sinr = signal / np.maximum(noise_watt + interference, 1e-30)
        rates_bps = cfg.bandwidth_hz * np.log2(1.0 + sinr)
        return rates_bps, sinr, interference

    def _build_interference_graph(
        self, actions: np.ndarray, scheduled_users: np.ndarray
    ) -> np.ndarray:
        graph = self._build_raw_interference_graph(actions, scheduled_users)
        max_value = float(np.max(graph))
        if max_value > 0:
            graph = graph / max_value
        return graph

    def _build_raw_interference_graph(
        self, actions: Optional[np.ndarray], scheduled_users: np.ndarray
    ) -> np.ndarray:
        cfg = self.config
        graph = np.zeros((cfg.num_cells, cfg.num_cells), dtype=float)
        tx_power_watt = dbm_to_watt(cfg.tx_power_dbm)
        for src_cell in range(cfg.num_cells):
            for dst_cell in range(cfg.num_cells):
                if src_cell == dst_cell:
                    continue
                if actions is not None and actions[src_cell] != actions[dst_cell]:
                    continue
                user_idx = scheduled_users[dst_cell]
                graph[src_cell, dst_cell] = (
                    tx_power_watt * self.large_scale_gains[src_cell, dst_cell, user_idx]
                )
        return graph
