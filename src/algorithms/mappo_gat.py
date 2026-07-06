from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from src.algorithms.features import build_node_features, feature_dim
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import GreedySinrPolicy, InterferenceLocalSearchPolicy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics


class GraphAttentionLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        self.attn_left = nn.Parameter(torch.empty(output_dim))
        self.attn_right = nn.Parameter(torch.empty(output_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_left.unsqueeze(0))
        nn.init.xavier_uniform_(self.attn_right.unsqueeze(0))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        n_nodes = x.shape[0]
        h = self.linear(x)
        left_scores = h @ self.attn_left
        right_scores = h @ self.attn_right
        scores = self.leaky_relu(left_scores[:, None] + right_scores[None, :])
        eye = torch.eye(n_nodes, dtype=torch.bool, device=x.device)
        mask = (adjacency > 0.0) | eye
        scores = scores.masked_fill(~mask, -1e9)
        attention = torch.softmax(scores, dim=1)
        return F.elu(attention @ h)


class GATActorCritic(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        action_dim: int,
        hidden_dim: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.Tanh(),
        )
        self.gat1 = GraphAttentionLayer(hidden_dim, embedding_dim)
        self.gat2 = GraphAttentionLayer(embedding_dim, embedding_dim)
        self.actor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, node_features: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(node_features)
        h = self.gat1(h, adjacency)
        h = self.gat2(h, adjacency)
        logits = self.actor(h)
        global_embedding = h.mean(dim=0)
        global_value = self.critic(global_embedding).squeeze(-1)
        values = global_value.expand(node_features.shape[0])
        return logits, values


@dataclass
class MAPPOGATConfig:
    episodes: int = 50
    gamma: float = 0.95
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    hidden_dim: int = 128
    embedding_dim: int = 64
    ppo_epochs: int = 4
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01
    bc_pretrain_episodes: int = 0
    bc_epochs: int = 4
    bc_learning_rate: float = 3e-4
    bc_regularization_coef: float = 0.0
    bc_regularization_final_coef: float | None = None
    bc_regularization_batch_size: int = 8
    bc_teacher: str = "greedy_sinr"
    mixed_teacher_ratio: float = 0.5
    teacher_max_passes: int = 2
    teacher_violation_weight: float = 100.0
    use_lagrangian_constraints: bool = False
    interference_constraint_target: float = 0.08
    qos_constraint_target: float = 0.005
    lagrangian_lr: float = 0.1
    lagrangian_max: float = 20.0
    constraint_reward_scale: float = 1.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MAPPOGATTrainer:
    name = "mappo_gat"

    def __init__(
        self,
        env_config: SpectrumEnvConfig,
        config: MAPPOGATConfig,
        seed: int,
        device: str = "cpu",
    ) -> None:
        self.env_config = env_config
        self.config = config
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self._bc_pretrained = False
        self._bc_samples: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.interference_lagrange = 0.0
        self.qos_lagrange = 0.0
        self.model = GATActorCritic(
            node_feature_dim=feature_dim(env_config.num_channels),
            action_dim=env_config.num_channels,
            hidden_dim=config.hidden_dim,
            embedding_dim=config.embedding_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

    def train(self) -> List[Dict[str, float]]:
        if self.config.bc_pretrain_episodes > 0 and not self._bc_pretrained:
            self.behavior_clone_from_teacher(
                episodes=self.config.bc_pretrain_episodes,
                seed=self.seed + 50_000,
            )
        rows: List[Dict[str, float]] = []
        for episode in range(self.config.episodes):
            rollout = self._collect_episode(episode)
            loss_info = self._update(rollout, episode)
            constraint_info = self._update_lagrange(rollout["summary"])
            rows.append({**rollout["summary"], **loss_info, **constraint_info})
        return rows

    def behavior_clone_from_greedy(self, episodes: int, seed: int) -> float:
        return self.behavior_clone_from_teacher(episodes, seed, teacher="greedy_sinr")

    def behavior_clone_from_teacher(
        self,
        episodes: int,
        seed: int,
        teacher: str | None = None,
    ) -> float:
        samples = []
        teacher_name = teacher or self.config.bc_teacher
        for episode in range(episodes):
            env_seed = seed + episode
            env = MultiCellSpectrumEnv(self.env_config, seed=env_seed)
            observation = env.reset(seed=env_seed)
            teachers = self._make_teachers()
            for policy in teachers.values():
                policy.reset()
            while True:
                features = build_node_features(
                    observation, env.action_size, env.num_agents
                )
                adjacency = np.asarray(
                    observation["interference_graph"], dtype=np.float32
                )
                actions = self._teacher_actions(
                    teacher_name, teachers, observation, env
                ).astype(np.int64)
                samples.append((features, adjacency, actions))
                observation, reward, terminated, truncated, info = env.step(actions)
                if terminated or truncated:
                    break

        if not samples:
            self._bc_pretrained = True
            return 0.0
        self._bc_samples = samples

        bc_optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.bc_learning_rate
        )
        last_loss = 0.0
        self.model.train()
        for _ in range(self.config.bc_epochs):
            indices = self.rng.permutation(len(samples))
            for index in indices:
                features, adjacency, actions = samples[int(index)]
                x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
                adj = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
                target = torch.as_tensor(actions, dtype=torch.long, device=self.device)
                logits, _ = self.model(x, adj)
                loss = F.cross_entropy(logits, target)
                bc_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                bc_optimizer.step()
                last_loss = float(loss.detach().cpu())
        self._bc_pretrained = True
        return last_loss

    def _make_teachers(self) -> Dict[str, object]:
        return {
            "greedy_sinr": GreedySinrPolicy(),
            "interference_local_search": InterferenceLocalSearchPolicy(
                max_passes=self.config.teacher_max_passes,
                violation_weight=self.config.teacher_violation_weight,
            ),
        }

    def _teacher_actions(
        self,
        teacher_name: str,
        teachers: Dict[str, object],
        observation: Dict[str, object],
        env: MultiCellSpectrumEnv,
    ) -> np.ndarray:
        normalized = teacher_name.strip().lower()
        if normalized in {"greedy", "greedy_sinr"}:
            return teachers["greedy_sinr"].act(observation, env)
        if normalized in {"local", "local_search", "interference_local_search"}:
            return teachers["interference_local_search"].act(observation, env)
        if normalized == "mixed":
            local_probability = min(max(self.config.mixed_teacher_ratio, 0.0), 1.0)
            selected = (
                "interference_local_search"
                if self.rng.random() < local_probability
                else "greedy_sinr"
            )
            return teachers[selected].act(observation, env)
        raise ValueError(
            "bc_teacher must be one of greedy_sinr, interference_local_search, mixed"
        )

    def evaluate(
        self,
        episodes: int,
        seed: int,
        use_safety_shield: bool = False,
        eval_env_config: SpectrumEnvConfig | None = None,
        shield_config: SafetyShieldConfig | None = None,
    ) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        env_config = eval_env_config or self.env_config
        self.model.eval()
        for episode in range(episodes):
            env_seed = seed + episode
            env = MultiCellSpectrumEnv(env_config, seed=env_seed)
            observation = env.reset(seed=env_seed)
            step_metrics = []
            correction_rates = []
            while True:
                features = build_node_features(
                    observation, env.action_size, env.num_agents
                )
                adjacency = np.asarray(
                    observation["interference_graph"], dtype=np.float32
                )
                x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
                adj = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    logits, _ = self.model(x, adj)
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
        feature_rows = []
        adjacency_rows = []
        action_rows = []
        logprob_rows = []
        value_rows = []
        reward_rows = []
        done_rows = []
        step_metrics = []
        episode_reward = 0.0

        while True:
            features = build_node_features(observation, env.action_size, env.num_agents)
            adjacency = np.asarray(observation["interference_graph"], dtype=np.float32)
            x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            adj = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                logits, values = self.model(x, adj)
                dist = Categorical(logits=logits)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)

            next_observation, reward, terminated, truncated, info = env.step(
                actions.cpu().numpy()
            )
            done = terminated or truncated
            feature_rows.append(features)
            adjacency_rows.append(adjacency)
            action_rows.append(actions.cpu().numpy())
            logprob_rows.append(log_probs.cpu().numpy())
            value_rows.append(values.cpu().numpy())
            constraint_penalty = self._constraint_penalty(info)
            shaped_reward = reward - constraint_penalty
            reward_rows.append(
                np.full(
                    env.num_agents,
                    shaped_reward * self.config.reward_scale,
                    dtype=np.float32,
                )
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
            "features": np.asarray(feature_rows, dtype=np.float32),
            "adjacency": np.asarray(adjacency_rows, dtype=np.float32),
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
                "interference_lagrange": float(self.interference_lagrange),
                "qos_lagrange": float(self.qos_lagrange),
            },
        }

    def _constraint_penalty(self, info: Dict[str, object]) -> float:
        if not self.config.use_lagrangian_constraints:
            return 0.0
        interference_excess = max(
            0.0,
            float(info["interference_violation_rate"])
            - self.config.interference_constraint_target,
        )
        qos_excess = max(
            0.0,
            float(info["qos_violation_rate"]) - self.config.qos_constraint_target,
        )
        return self.config.constraint_reward_scale * (
            self.interference_lagrange * interference_excess
            + self.qos_lagrange * qos_excess
        )

    def _update_lagrange(self, summary: Dict[str, float]) -> Dict[str, float]:
        if not self.config.use_lagrangian_constraints:
            return {
                "interference_lagrange": float(self.interference_lagrange),
                "qos_lagrange": float(self.qos_lagrange),
                "interference_constraint_gap": 0.0,
                "qos_constraint_gap": 0.0,
            }
        interference_gap = (
            float(summary["avg_interference_violation_rate"])
            - self.config.interference_constraint_target
        )
        qos_gap = float(summary["avg_qos_violation_rate"]) - self.config.qos_constraint_target
        self.interference_lagrange = float(
            np.clip(
                self.interference_lagrange
                + self.config.lagrangian_lr * interference_gap,
                0.0,
                self.config.lagrangian_max,
            )
        )
        self.qos_lagrange = float(
            np.clip(
                self.qos_lagrange + self.config.lagrangian_lr * qos_gap,
                0.0,
                self.config.lagrangian_max,
            )
        )
        return {
            "interference_lagrange": float(self.interference_lagrange),
            "qos_lagrange": float(self.qos_lagrange),
            "interference_constraint_gap": float(interference_gap),
            "qos_constraint_gap": float(qos_gap),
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

    def _evaluate_rollout(
        self, features: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_rows = []
        value_rows = []
        for step in range(features.shape[0]):
            logits, values = self.model(features[step], adjacency[step])
            logits_rows.append(logits)
            value_rows.append(values)
        return torch.stack(logits_rows, dim=0), torch.stack(value_rows, dim=0)

    def _update(self, rollout: Dict[str, object], episode: int) -> Dict[str, float]:
        features = torch.as_tensor(
            np.asarray(rollout["features"]), dtype=torch.float32, device=self.device
        )
        adjacency = torch.as_tensor(
            np.asarray(rollout["adjacency"]), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            np.asarray(rollout["actions"]), dtype=torch.long, device=self.device
        )
        old_log_probs = torch.as_tensor(
            np.asarray(rollout["log_probs"]), dtype=torch.float32, device=self.device
        )
        advantages = torch.as_tensor(
            np.asarray(rollout["advantages"]), dtype=torch.float32, device=self.device
        )
        returns = torch.as_tensor(
            np.asarray(rollout["returns"]), dtype=torch.float32, device=self.device
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        last_policy_loss = 0.0
        last_value_loss = 0.0
        last_entropy = 0.0
        bc_regularization_coef = self._bc_regularization_coef(episode)
        bc_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        for _ in range(self.config.ppo_epochs):
            logits, values = self._evaluate_rollout(features, adjacency)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions)
            ratio = torch.exp(log_probs - old_log_probs)
            unclipped = ratio * advantages
            clipped = (
                torch.clamp(
                    ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio
                )
                * advantages
            )
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * (returns - values).pow(2).mean()
            entropy = dist.entropy().mean()
            bc_loss = self._bc_regularization_loss(bc_regularization_coef)
            loss = (
                policy_loss
                + self.config.value_coef * value_loss
                - self.config.entropy_coef * entropy
                + bc_regularization_coef * bc_loss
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
            "bc_regularization_coef": float(bc_regularization_coef),
            "bc_loss": float(bc_loss.detach().cpu())
            if isinstance(bc_loss, torch.Tensor)
            else 0.0,
        }

    def _bc_regularization_coef(self, episode: int) -> float:
        start = float(self.config.bc_regularization_coef)
        final = self.config.bc_regularization_final_coef
        if final is None:
            return start
        if self.config.episodes <= 1:
            return float(final)
        fraction = min(max(episode / (self.config.episodes - 1), 0.0), 1.0)
        return float(start + fraction * (float(final) - start))

    def _bc_regularization_loss(self, regularization_coef: float) -> torch.Tensor:
        if regularization_coef <= 0.0 or not self._bc_samples:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        batch_size = min(
            self.config.bc_regularization_batch_size,
            len(self._bc_samples),
        )
        indices = self.rng.choice(len(self._bc_samples), size=batch_size, replace=False)
        losses = []
        for index in indices:
            features, adjacency, actions = self._bc_samples[int(index)]
            x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            adj = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
            target = torch.as_tensor(actions, dtype=torch.long, device=self.device)
            logits, _ = self.model(x, adj)
            losses.append(F.cross_entropy(logits, target))
        return torch.stack(losses).mean()
