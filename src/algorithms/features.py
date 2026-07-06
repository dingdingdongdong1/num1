from __future__ import annotations

from typing import Any, Dict

import numpy as np


def build_node_features(
    observation: Dict[str, Any],
    num_channels: int,
    num_agents: int,
) -> np.ndarray:
    """Convert an environment observation into per-agent feature vectors."""
    loads = np.asarray(observation["cell_loads_norm"], dtype=np.float32)
    loads = np.log1p(np.maximum(loads, 0.0))[:, None]
    positions = np.asarray(
        observation.get("base_station_positions_norm"), dtype=np.float32
    )
    if positions.ndim != 2 or positions.shape[0] != num_agents:
        positions = np.zeros((num_agents, 2), dtype=np.float32)

    last_channels = np.asarray(observation["last_channels"], dtype=int)
    last_one_hot = np.eye(num_channels, dtype=np.float32)[last_channels]

    occupancy = np.asarray(observation["channel_occupancy"], dtype=np.float32)
    occupancy = (occupancy / max(num_agents, 1))[None, :]
    occupancy = np.repeat(occupancy, num_agents, axis=0)

    graph = np.asarray(observation["interference_graph"], dtype=np.float32)
    outgoing = graph.sum(axis=1, keepdims=True)
    incoming = graph.sum(axis=0, keepdims=True).T
    max_incoming = graph.max(axis=0, keepdims=True).T
    same_channel_neighbors = np.zeros((num_agents, 1), dtype=np.float32)
    for idx in range(num_agents):
        same_channel_neighbors[idx, 0] = np.sum(last_channels == last_channels[idx]) - 1
    same_channel_neighbors /= max(num_agents - 1, 1)

    return np.concatenate(
        [
            loads,
            positions,
            last_one_hot,
            occupancy,
            outgoing,
            incoming,
            max_incoming,
            same_channel_neighbors,
        ],
        axis=1,
    ).astype(np.float32)


def feature_dim(num_channels: int) -> int:
    return 1 + 2 + num_channels + num_channels + 4
