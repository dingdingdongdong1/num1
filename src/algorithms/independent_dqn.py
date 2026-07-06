from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.algorithms.features import build_node_features, feature_dim
from src.algorithms.replay_buffer import ReplayBuffer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class IndependentDQNConfig:
    episodes: int = 50
    gamma: float = 0.95
    learning_rate: float = 1e-3
    hidden_dim: int = 128
    replay_capacity: int = 50_000
    batch_size: int = 128
    warmup_steps: int = 200
    target_update_interval: int = 100
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 4_000
    reward_scale: float = 0.01

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class IndependentDQNTrainer:
    name = "independent_dqn"

    def __init__(
        self,
        env_config: SpectrumEnvConfig,
        config: IndependentDQNConfig,
        seed: int,
        device: str = "cpu",
    ) -> None:
        self.env_config = env_config
        self.config = config
        self.seed = seed
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        obs_dim = feature_dim(env_config.num_channels)
        self.q_network = QNetwork(obs_dim, env_config.num_channels, config.hidden_dim).to(
            self.device
        )
        self.target_network = QNetwork(
            obs_dim, env_config.num_channels, config.hidden_dim
        ).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(), lr=config.learning_rate
        )
        self.replay = ReplayBuffer(config.replay_capacity, seed=seed)
        self.total_steps = 0

    def train(self) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for episode in range(self.config.episodes):
            env = MultiCellSpectrumEnv(self.env_config, seed=self.seed + episode)
            observation = env.reset(seed=self.seed + episode)
            episode_reward = 0.0
            losses = []
            step_metrics = []

            while True:
                features = build_node_features(
                    observation, env.action_size, env.num_agents
                )
                actions = self._select_actions(features)
                next_observation, reward, terminated, truncated, info = env.step(actions)
                next_features = build_node_features(
                    next_observation, env.action_size, env.num_agents
                )
                done = terminated or truncated
                scaled_reward = float(reward) * self.config.reward_scale
                for agent_idx in range(env.num_agents):
                    self.replay.add(
                        features[agent_idx],
                        int(actions[agent_idx]),
                        scaled_reward,
                        next_features[agent_idx],
                        done,
                    )

                loss = self._update()
                if loss is not None:
                    losses.append(loss)

                self.total_steps += 1
                if self.total_steps % self.config.target_update_interval == 0:
                    self.target_network.load_state_dict(self.q_network.state_dict())

                episode_reward += float(reward)
                step_metrics.append(info)
                observation = next_observation
                if done:
                    break

            rows.append(self._episode_row(episode, episode_reward, losses, step_metrics))
        return rows

    def evaluate(
        self,
        episodes: int,
        seed: int,
        use_safety_shield: bool = False,
        shield_config: SafetyShieldConfig | None = None,
    ) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        self.q_network.eval()
        for episode in range(episodes):
            env_seed = seed + episode
            env = MultiCellSpectrumEnv(self.env_config, seed=env_seed)
            observation = env.reset(seed=env_seed)
            step_metrics = []
            correction_rates = []
            while True:
                features = build_node_features(
                    observation, env.action_size, env.num_agents
                )
                with torch.no_grad():
                    x = torch.as_tensor(
                        features, dtype=torch.float32, device=self.device
                    )
                    actions = (
                        self.q_network(x).argmax(dim=-1).cpu().numpy().astype(int)
                    )
                if use_safety_shield:
                    proposed_actions = actions.copy()
                    actions = repair_actions(env, actions, shield_config)
                    correction_rates.append(float(np.mean(proposed_actions != actions)))
                else:
                    correction_rates.append(0.0)
                observation, reward, terminated, truncated, info = env.step(actions)
                step_metrics.append(info)
                if terminated or truncated:
                    break
            metrics = average_step_metrics(step_metrics)
            metrics["avg_shield_correction_rate"] = float(np.mean(correction_rates))
            rows.append(
                {
                    "method": self.name,
                    "category": "rl",
                    "seed": seed,
                    "eval_episode": episode,
                    **metrics,
                }
            )
        self.q_network.train()
        return rows

    def _select_actions(self, features: np.ndarray) -> np.ndarray:
        epsilon = self._epsilon()
        if self.rng.random() < epsilon:
            return self.rng.integers(
                0, self.env_config.num_channels, size=self.env_config.num_cells
            )
        with torch.no_grad():
            x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            q_values = self.q_network(x)
            return q_values.argmax(dim=-1).cpu().numpy().astype(int)

    def _epsilon(self) -> float:
        cfg = self.config
        frac = min(1.0, self.total_steps / max(cfg.epsilon_decay_steps, 1))
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    def _update(self) -> float | None:
        cfg = self.config
        if len(self.replay) < max(cfg.batch_size, cfg.warmup_steps):
            return None
        batch = self.replay.sample(cfg.batch_size)
        obs = torch.as_tensor(batch.observations, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(
            batch.next_observations, dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device)

        q_values = self.q_network(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_obs).max(dim=1).values
            target = rewards + cfg.gamma * (1.0 - dones) * next_q
        loss = F.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.detach().cpu())

    def _episode_row(
        self,
        episode: int,
        episode_reward: float,
        losses: List[float],
        step_metrics: List[Dict[str, float]],
    ) -> Dict[str, float]:
        return {
            "algorithm": self.name,
            "episode": episode,
            "reward": episode_reward,
            "loss": float(np.mean(losses)) if losses else 0.0,
            "epsilon": self._epsilon(),
            "avg_sum_rate_mbps": float(np.mean([m["sum_rate_mbps"] for m in step_metrics])),
            "avg_queue_backlog_mbits": float(
                np.mean([m["queue_backlog_mbits"] for m in step_metrics])
            ),
            "avg_mean_queue_bits": float(
                np.mean([m["mean_queue_bits"] for m in step_metrics])
            ),
            "avg_jain_fairness": float(np.mean([m["jain_fairness"] for m in step_metrics])),
            "avg_interference_violation_rate": float(
                np.mean([m["interference_violation_rate"] for m in step_metrics])
            ),
            "avg_qos_violation_rate": float(
                np.mean([m["qos_violation_rate"] for m in step_metrics])
            ),
            "avg_switching_rate": float(np.mean([m["switching_rate"] for m in step_metrics])),
        }
