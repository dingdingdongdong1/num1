from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


METHODS = [
    "greedy_sinr",
    "interference_local_search",
    "mappo_gat_bc",
    "mappo_gat_bc_shielded",
    "mappo_gat_bc_repair_bc",
    "mappo_gat_bc_repair_bc_shielded",
]
METRICS = [
    "avg_sum_rate_mbps",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_switching_rate",
    "avg_queue_backlog_mbits",
    "avg_shield_correction_rate",
    "avg_reward",
]
DISPLAY_NAMES = {
    "interference_local_search": "Local search",
    "mappo_gat_bc": "MAPPO-GAT-BC raw",
    "mappo_gat_bc_shielded": "MAPPO-GAT-BC+Shield",
    "mappo_gat_bc_repair_bc": "Repair-BC raw",
    "mappo_gat_bc_repair_bc_shielded": "Repair-BC+Shield",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pilot repair-aware imitation by distilling shield repairs into MAPPO-GAT-BC."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--arrival-lambda", type=float, default=6.0)
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument("--repair-episodes", type=int, default=20)
    parser.add_argument("--repair-epochs", type=int, default=2)
    parser.add_argument("--repair-learning-rate", type=float, default=1e-4)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/repair_aware_imitation_v1"),
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def make_env_config(args: argparse.Namespace) -> SpectrumEnvConfig:
    return SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
        arrival_packets_lambda=args.arrival_lambda,
        initial_queue_packets_lambda=max(args.arrival_lambda, 1.0),
    )


def actor_actions(
    trainer: MAPPOGATTrainer,
    observation: Dict[str, object],
    env: MultiCellSpectrumEnv,
) -> np.ndarray:
    features = build_node_features(observation, env.action_size, env.num_agents)
    adjacency = np.asarray(observation["interference_graph"], dtype=np.float32)
    x = torch.as_tensor(features, dtype=torch.float32, device=trainer.device)
    adj = torch.as_tensor(adjacency, dtype=torch.float32, device=trainer.device)
    with torch.no_grad():
        logits, _ = trainer.model(x, adj)
        return logits.argmax(dim=-1).cpu().numpy().astype(int)


def run_baseline_episode(
    method: str,
    env_config: SpectrumEnvConfig,
    env_seed: int,
    policy_seed: int,
) -> Dict[str, float]:
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    policy = make_policy(method, seed=policy_seed)
    policy.reset()
    step_metrics = []
    while True:
        actions = policy.act(observation, env)
        observation, _, terminated, truncated, info = env.step(actions)
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = 0.0
    return metrics


def evaluate_actor_episode(
    trainer: MAPPOGATTrainer,
    env_config: SpectrumEnvConfig,
    shield_config: SafetyShieldConfig,
    seed: int,
    eval_episode: int,
    use_shield: bool,
) -> Dict[str, float]:
    env_seed = seed + 20_000 + eval_episode
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    step_metrics = []
    correction_rates = []
    trainer.model.eval()
    while True:
        actions = actor_actions(trainer, observation, env)
        if use_shield:
            proposed_actions = actions.copy()
            actions = repair_actions(env, actions, shield_config)
            correction_rates.append(float(np.mean(proposed_actions != actions)))
        else:
            correction_rates.append(0.0)
        observation, _, terminated, truncated, info = env.step(actions)
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = float(np.mean(correction_rates))
    return metrics


def collect_repair_samples(
    trainer: MAPPOGATTrainer,
    env_config: SpectrumEnvConfig,
    shield_config: SafetyShieldConfig,
    episodes: int,
    seed: int,
) -> tuple[List[tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, float]]:
    samples: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    correction_rates = []
    trainer.model.eval()
    for episode in range(episodes):
        env_seed = seed + 30_000 + episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        while True:
            features = build_node_features(observation, env.action_size, env.num_agents)
            adjacency = np.asarray(observation["interference_graph"], dtype=np.float32)
            raw_actions = actor_actions(trainer, observation, env)
            repaired_actions = repair_actions(env, raw_actions.copy(), shield_config)
            correction_rates.append(float(np.mean(raw_actions != repaired_actions)))
            samples.append((features, adjacency, repaired_actions.astype(np.int64)))
            observation, _, terminated, truncated, _ = env.step(repaired_actions)
            if terminated or truncated:
                break
    return samples, {
        "repair_sample_count": float(len(samples)),
        "repair_label_correction_rate": float(np.mean(correction_rates))
        if correction_rates
        else 0.0,
    }


def repair_imitation_update(
    trainer: MAPPOGATTrainer,
    samples: List[tuple[np.ndarray, np.ndarray, np.ndarray]],
    epochs: int,
    learning_rate: float,
) -> Dict[str, float]:
    if not samples:
        return {"repair_bc_loss": 0.0}
    optimizer = torch.optim.Adam(trainer.model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(trainer.seed + 700_000)
    last_loss = 0.0
    trainer.model.train()
    for _ in range(epochs):
        for index in rng.permutation(len(samples)):
            features, adjacency, targets = samples[int(index)]
            x = torch.as_tensor(features, dtype=torch.float32, device=trainer.device)
            adj = torch.as_tensor(adjacency, dtype=torch.float32, device=trainer.device)
            target = torch.as_tensor(targets, dtype=torch.long, device=trainer.device)
            logits, _ = trainer.model(x, adj)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                trainer.model.parameters(), trainer.config.max_grad_norm
            )
            optimizer.step()
            last_loss = float(loss.detach().cpu())
    return {"repair_bc_loss": last_loss}


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    aggregations = {metric: ["mean", "std"] for metric in METRICS}
    summary = frame.groupby(["method", "category"], as_index=False).agg(aggregations)
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    order = {method: index for index, method in enumerate(METHODS)}
    summary["_order"] = summary["method"].map(order).fillna(99)
    return summary.sort_values(["_order", "method"]).drop(columns=["_order"])


def write_compact_table(summary: pd.DataFrame, output_dir: Path) -> None:
    methods = [
        "interference_local_search",
        "mappo_gat_bc",
        "mappo_gat_bc_shielded",
        "mappo_gat_bc_repair_bc",
        "mappo_gat_bc_repair_bc_shielded",
    ]
    rows = []
    for method in methods:
        row = summary[summary["method"] == method]
        if row.empty:
            continue
        item = row.iloc[0]
        rows.append(
            {
                "method": DISPLAY_NAMES.get(method, method),
                "rate": float(item["avg_sum_rate_mbps_mean"]),
                "interf": float(item["avg_interference_violation_rate_mean"]),
                "qos": float(item["avg_qos_violation_rate_mean"]),
                "backlog": float(item["avg_queue_backlog_mbits_mean"]),
                "corr": float(item["avg_shield_correction_rate_mean"])
                if method.endswith("_shielded")
                else float("nan"),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "repair_aware_imitation_table.csv", index=False)
    table.to_latex(
        output_dir / "repair_aware_imitation_table.tex",
        index=False,
        escape=True,
        na_rep="--",
        float_format="%.3f",
    )


def plot_repair_imitation(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    rows = summary[
        summary["method"].isin(
            [
                "mappo_gat_bc",
                "mappo_gat_bc_repair_bc",
                "mappo_gat_bc_shielded",
                "mappo_gat_bc_repair_bc_shielded",
            ]
        )
    ].copy()
    axis.scatter(
        rows["avg_interference_violation_rate_mean"],
        rows["avg_sum_rate_mbps_mean"],
        s=70,
    )
    for _, row in rows.iterrows():
        axis.annotate(
            DISPLAY_NAMES.get(str(row["method"]), str(row["method"])),
            (
                float(row["avg_interference_violation_rate_mean"]),
                float(row["avg_sum_rate_mbps_mean"]),
            ),
            fontsize=8,
            xytext=(4, 3),
            textcoords="offset points",
        )
    axis.set_xlabel("Interference violation")
    axis.set_ylabel("Sum rate (Mbps)")
    axis.set_title("Repair-aware imitation pilot")
    fig.savefig(output_dir / "repair_aware_imitation_tradeoff.png", dpi=260)
    plt.close(fig)


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, object]],
    train_rows: List[Dict[str, object]],
    repair_rows: List[Dict[str, object]],
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)
    if repair_rows:
        write_csv(output_dir / "repair_imitation_metrics.csv", repair_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    write_compact_table(summary, output_dir)
    plot_repair_imitation(summary, output_dir)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env_config = make_env_config(args)
    shield_config = SafetyShieldConfig(
        max_passes=args.shield_max_passes,
        violation_weight=args.shield_violation_weight,
        switching_weight=args.shield_switching_weight,
    )
    run_config = {
        "seeds": args.seeds,
        "methods": METHODS,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "repair_episodes": args.repair_episodes,
        "repair_epochs": args.repair_epochs,
        "repair_learning_rate": args.repair_learning_rate,
        "shield_config": {
            "max_passes": args.shield_max_passes,
            "violation_weight": args.shield_violation_weight,
            "switching_weight": args.shield_switching_weight,
        },
        "device": device,
        "env_config": env_config.to_dict(),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, object]] = []
    train_rows: List[Dict[str, object]] = []
    repair_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        for method in ["greedy_sinr", "interference_local_search"]:
            for eval_episode in range(args.eval_episodes):
                metrics = run_baseline_episode(
                    method,
                    env_config,
                    env_seed=seed + 10_000 + eval_episode,
                    policy_seed=seed + eval_episode,
                )
                eval_rows.append(
                    {
                        "method": method,
                        "category": "baseline",
                        "seed": seed,
                        "eval_episode": eval_episode,
                        **metrics,
                    }
                )

        algo_config = MAPPOGATConfig(
            episodes=args.train_episodes,
            hidden_dim=args.hidden_dim,
            bc_pretrain_episodes=args.bc_pretrain_episodes,
            learning_rate=1e-4,
            bc_regularization_coef=args.bc_regularization_coef,
            bc_teacher="greedy_sinr",
        )
        trainer = MAPPOGATTrainer(env_config, algo_config, seed=seed, device=device)
        for row in trainer.train():
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})

        for method, use_shield in [
            ("mappo_gat_bc", False),
            ("mappo_gat_bc_shielded", True),
        ]:
            for eval_episode in range(args.eval_episodes):
                metrics = evaluate_actor_episode(
                    trainer,
                    env_config,
                    shield_config,
                    seed,
                    eval_episode,
                    use_shield,
                )
                eval_rows.append(
                    {
                        "method": method,
                        "category": "rl_shielded" if use_shield else "rl",
                        "seed": seed,
                        "eval_episode": eval_episode,
                        **metrics,
                    }
                )

        samples, sample_info = collect_repair_samples(
            trainer,
            env_config,
            shield_config,
            args.repair_episodes,
            seed,
        )
        update_info = repair_imitation_update(
            trainer,
            samples,
            args.repair_epochs,
            args.repair_learning_rate,
        )
        repair_rows.append(
            {
                "method": "mappo_gat_bc_repair_bc",
                "seed": seed,
                **sample_info,
                **update_info,
            }
        )

        for method, use_shield in [
            ("mappo_gat_bc_repair_bc", False),
            ("mappo_gat_bc_repair_bc_shielded", True),
        ]:
            for eval_episode in range(args.eval_episodes):
                metrics = evaluate_actor_episode(
                    trainer,
                    env_config,
                    shield_config,
                    seed,
                    eval_episode,
                    use_shield,
                )
                eval_rows.append(
                    {
                        "method": method,
                        "category": "rl_shielded" if use_shield else "rl",
                        "seed": seed,
                        "eval_episode": eval_episode,
                        **metrics,
                    }
                )
        flush_outputs(args.output_dir, eval_rows, train_rows, repair_rows)

    print("Repair-aware imitation experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(pd.read_csv(args.output_dir / "repair_aware_imitation_table.csv").to_string(index=False))


if __name__ == "__main__":
    main()
