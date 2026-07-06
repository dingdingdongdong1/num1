from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from src.algorithms.features import build_node_features, feature_dim
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics


class IndependentActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.actor(h), self.critic(h).squeeze(-1)


@dataclass
class IndependentPPOConfig:
    episodes: int = 50
    gamma: float = 0.95
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    hidden_dim: int = 128
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class IndependentPPOTrainer:
    name = "independent_ppo"

    def __init__(
        self,
        env_config: SpectrumEnvConfig,
        config: IndependentPPOConfig,
        seed: int,
        device: str = "cpu",
    ) -> None:
        self.env_config = env_config
        self.config = config
        self.seed = seed
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.model = IndependentActorCritic(
            feature_dim(env_config.num_channels),
            env_config.num_channels,
            config.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

    def train(self) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for episode in range(self.config.episodes):
            rollout = self._collect_episode(episode)
            loss_info = self._update(rollout)
            rows.append({**rollout["summary"], **loss_info})
        return rows

    def evaluate(
        self,
        episodes: int,
        seed: int,
        use_safety_shield: bool = False,
        shield_config: SafetyShieldConfig | None = None,
    ) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        self.model.eval()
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
                x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    logits, _ = self.model(x)
                    actions = logits.argmax(dim=-1).cpu().numpy().astype(int)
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
        self.model.train()
        return rows

    def _collect_episode(self, episode: int) -> Dict[str, object]:
        env = MultiCellSpectrumEnv(self.env_config, seed=self.seed + episode)
        observation = env.reset(seed=self.seed + episode)
        obs_rows = []
        action_rows = []
        logprob_rows = []
        value_rows = []
        reward_rows = []
        done_rows = []
        step_metrics = []
        episode_reward = 0.0

        while True:
            features = build_node_features(observation, env.action_size, env.num_agents)
            x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                logits, values = self.model(x)
                dist = Categorical(logits=logits)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)

            next_observation, reward, terminated, truncated, info = env.step(
                actions.cpu().numpy()
            )
            done = terminated or truncated
            obs_rows.append(features)
            action_rows.append(actions.cpu().numpy())
            logprob_rows.append(log_probs.cpu().numpy())
            value_rows.append(values.cpu().numpy())
            reward_rows.append(
                np.full(env.num_agents, reward * self.config.reward_scale, dtype=np.float32)
            )
            done_rows.append(np.full(env.num_agents, done, dtype=np.float32))
            step_metrics.append(info)
            episode_reward += float(reward)
            observation = next_observation
            if done:
                break

        values = np.asarray(value_rows, dtype=np.float32)
        rewards = np.asarray(reward_rows, dtype=np.float32)
        dones = np.asarray(done_rows, dtype=np.float32)
        advantages, returns = self._compute_gae(rewards, values, dones)
        return {
            "observations": np.asarray(obs_rows, dtype=np.float32),
            "actions": np.asarray(action_rows, dtype=np.int64),
            "log_probs": np.asarray(logprob_rows, dtype=np.float32),
            "advantages": advantages,
            "returns": returns,
            "summary": {
                "algorithm": self.name,
                "episode": episode,
                "reward": episode_reward,
                "avg_sum_rate_mbps": float(
                    np.mean([m["sum_rate_mbps"] for m in step_metrics])
                ),
                "avg_queue_backlog_mbits": float(
                    np.mean([m["queue_backlog_mbits"] for m in step_metrics])
                ),
                "avg_mean_queue_bits": float(
                    np.mean([m["mean_queue_bits"] for m in step_metrics])
                ),
                "avg_jain_fairness": float(
                    np.mean([m["jain_fairness"] for m in step_metrics])
                ),
                "avg_interference_violation_rate": float(
                    np.mean([m["interference_violation_rate"] for m in step_metrics])
                ),
                "avg_qos_violation_rate": float(
                    np.mean([m["qos_violation_rate"] for m in step_metrics])
                ),
                "avg_switching_rate": float(
                    np.mean([m["switching_rate"] for m in step_metrics])
                ),
            },
        }

    def _compute_gae(
        self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_advantage = np.zeros(rewards.shape[1], dtype=np.float32)
        next_value = np.zeros(rewards.shape[1], dtype=np.float32)
        for step in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[step]
            delta = rewards[step] + self.config.gamma * next_value * mask - values[step]
            last_advantage = (
                delta + self.config.gamma * self.config.gae_lambda * mask * last_advantage
            )
            advantages[step] = last_advantage
            next_value = values[step]
        returns = advantages + values
        return advantages, returns

    def _update(self, rollout: Dict[str, object]) -> Dict[str, float]:
        observations = torch.as_tensor(
            np.asarray(rollout["observations"]).reshape(-1, feature_dim(self.env_config.num_channels)),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            np.asarray(rollout["actions"]).reshape(-1),
            dtype=torch.long,
            device=self.device,
        )
        old_log_probs = torch.as_tensor(
            np.asarray(rollout["log_probs"]).reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        advantages = torch.as_tensor(
            np.asarray(rollout["advantages"]).reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        returns = torch.as_tensor(
            np.asarray(rollout["returns"]).reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = observations.shape[0]
        last_policy_loss = 0.0
        last_value_loss = 0.0
        last_entropy = 0.0
        for _ in range(self.config.ppo_epochs):
            permutation = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                logits, values = self.model(observations[indices])
                dist = Categorical(logits=logits)
                log_probs = dist.log_prob(actions[indices])
                ratio = torch.exp(log_probs - old_log_probs[indices])
                unclipped = ratio * advantages[indices]
                clipped = (
                    torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio)
                    * advantages[indices]
                )
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = 0.5 * (returns[indices] - values).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                last_policy_loss = float(policy_loss.detach().cpu())
                last_value_loss = float(value_loss.detach().cpu())
                last_entropy = float(entropy.detach().cpu())
        return {
            "policy_loss": last_policy_loss,
            "value_loss": last_value_loss,
            "entropy": last_entropy,
        }
