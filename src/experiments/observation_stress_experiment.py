from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


STRESS_CONFIGS = {
    "clean": {"noise": False, "delay": False},
    "noise": {"noise": True, "delay": False},
    "delay": {"noise": False, "delay": True},
    "delay_noise": {"noise": True, "delay": True},
}
METHODS = [
    "greedy_sinr",
    "interference_local_search",
    "mappo_gat_bc",
    "mappo_gat_bc_shielded",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate sensitivity to noisy or delayed observations."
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
    parser.add_argument("--noise-fraction", type=float, default=0.10)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/observation_stress_v1"),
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


def copy_observation(observation: Dict[str, object]) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for key, value in observation.items():
        if isinstance(value, np.ndarray):
            output[key] = value.copy()
        else:
            output[key] = copy.deepcopy(value)
    return output


def noisy_observation(
    observation: Dict[str, object],
    noise_fraction: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    stressed = copy_observation(observation)
    for key in [
        "cell_loads_bits",
        "cell_loads_norm",
        "interference_graph",
        "potential_interference_graph",
    ]:
        if key not in stressed:
            continue
        values = np.asarray(stressed[key], dtype=np.float32)
        noise = rng.normal(loc=1.0, scale=noise_fraction, size=values.shape)
        stressed[key] = np.maximum(values * noise, 0.0).astype(np.float32)
    return stressed


def visible_observation(
    current_observation: Dict[str, object],
    delayed_observation: Dict[str, object],
    stress_name: str,
    noise_fraction: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    config = STRESS_CONFIGS[stress_name]
    base = delayed_observation if config["delay"] else current_observation
    visible = copy_observation(base)
    if config["noise"]:
        visible = noisy_observation(visible, noise_fraction, rng)
    return visible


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


def evaluate_baseline_episode(
    method: str,
    env_config: SpectrumEnvConfig,
    stress_name: str,
    args: argparse.Namespace,
    env_seed: int,
    policy_seed: int,
) -> Dict[str, float]:
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    delayed_observation = copy_observation(observation)
    rng = np.random.default_rng(policy_seed + 100_000)
    policy = make_policy(method, seed=policy_seed)
    policy.reset()
    step_metrics = []
    while True:
        visible = visible_observation(
            observation,
            delayed_observation,
            stress_name,
            args.noise_fraction,
            rng,
        )
        actions = policy.act(visible, env)
        previous_observation = copy_observation(observation)
        observation, _, terminated, truncated, info = env.step(actions)
        delayed_observation = previous_observation
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = 0.0
    return metrics


def evaluate_actor_episode(
    trainer: MAPPOGATTrainer,
    env_config: SpectrumEnvConfig,
    stress_name: str,
    args: argparse.Namespace,
    seed: int,
    eval_episode: int,
    use_shield: bool,
    shield_config: SafetyShieldConfig,
) -> Dict[str, float]:
    env_seed = seed + 20_000 + eval_episode
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    delayed_observation = copy_observation(observation)
    rng = np.random.default_rng(seed + 200_000 + eval_episode)
    step_metrics = []
    correction_rates = []
    trainer.model.eval()
    while True:
        visible = visible_observation(
            observation,
            delayed_observation,
            stress_name,
            args.noise_fraction,
            rng,
        )
        actions = actor_actions(trainer, visible, env)
        if use_shield:
            proposed_actions = actions.copy()
            actions = repair_actions(env, actions, shield_config)
            correction_rates.append(float(np.mean(proposed_actions != actions)))
        else:
            correction_rates.append(0.0)
        previous_observation = copy_observation(observation)
        observation, _, terminated, truncated, info = env.step(actions)
        delayed_observation = previous_observation
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = float(np.mean(correction_rates))
    return metrics


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    aggregations = {metric: ["mean", "std"] for metric in METRICS}
    summary = frame.groupby(
        ["stress_config_name", "method", "category"], as_index=False
    ).agg(aggregations)
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    order = {"clean": 0, "noise": 1, "delay": 2, "delay_noise": 3}
    summary["_order"] = summary["stress_config_name"].map(order).fillna(99)
    return summary.sort_values(["_order", "method"]).drop(columns=["_order"])


def write_compact_table(summary: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    for _, item in summary.iterrows():
        if item["method"] not in METHODS:
            continue
        rows.append(
            {
                "stress": item["stress_config_name"],
                "method": item["method"],
                "rate": float(item["avg_sum_rate_mbps_mean"]),
                "interf": float(item["avg_interference_violation_rate_mean"]),
                "qos": float(item["avg_qos_violation_rate_mean"]),
                "backlog": float(item["avg_queue_backlog_mbits_mean"]),
                "corr": float(item["avg_shield_correction_rate_mean"])
                if str(item["method"]).endswith("_shielded")
                else float("nan"),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "observation_stress_table.csv", index=False)
    table.to_latex(
        output_dir / "observation_stress_table.tex",
        index=False,
        escape=True,
        na_rep="--",
        float_format="%.3f",
    )


def plot_stress(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    order = ["clean", "noise", "delay", "delay_noise"]
    for method, rows in summary.groupby("method"):
        if method not in {"mappo_gat_bc_shielded", "interference_local_search"}:
            continue
        rows = rows.set_index("stress_config_name").loc[order].reset_index()
        axis.plot(
            rows["stress_config_name"],
            rows["avg_interference_violation_rate_mean"],
            marker="o",
            label=method,
        )
    axis.set_xlabel("Observation stress")
    axis.set_ylabel("Interference violation")
    axis.set_title("Observation stress diagnostic")
    axis.legend(fontsize=8)
    fig.savefig(output_dir / "observation_stress_interference.png", dpi=260)
    plt.close(fig)


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, object]],
    train_rows: List[Dict[str, object]],
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    write_compact_table(summary, output_dir)
    plot_stress(summary, output_dir)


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
        "stress_configs": STRESS_CONFIGS,
        "methods": METHODS,
        "noise_fraction": args.noise_fraction,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "shield_config": {
            "max_passes": args.shield_max_passes,
            "violation_weight": args.shield_violation_weight,
            "switching_weight": args.shield_switching_weight,
        },
        "device": device,
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, object]] = []
    train_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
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

        for stress_name in STRESS_CONFIGS:
            for method in ["greedy_sinr", "interference_local_search"]:
                for eval_episode in range(args.eval_episodes):
                    metrics = evaluate_baseline_episode(
                        method,
                        env_config,
                        stress_name,
                        args,
                        env_seed=seed + 10_000 + eval_episode,
                        policy_seed=seed + eval_episode,
                    )
                    eval_rows.append(
                        {
                            "stress_config_name": stress_name,
                            "method": method,
                            "category": "baseline",
                            "seed": seed,
                            "eval_episode": eval_episode,
                            **metrics,
                        }
                    )
            for method, use_shield in [
                ("mappo_gat_bc", False),
                ("mappo_gat_bc_shielded", True),
            ]:
                for eval_episode in range(args.eval_episodes):
                    metrics = evaluate_actor_episode(
                        trainer,
                        env_config,
                        stress_name,
                        args,
                        seed,
                        eval_episode,
                        use_shield,
                        shield_config,
                    )
                    eval_rows.append(
                        {
                            "stress_config_name": stress_name,
                            "method": method,
                            "category": "rl_shielded" if use_shield else "rl",
                            "seed": seed,
                            "eval_episode": eval_episode,
                            **metrics,
                        }
                    )
        flush_outputs(args.output_dir, eval_rows, train_rows)

    print("Observation stress experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(pd.read_csv(args.output_dir / "observation_stress_table.csv").to_string(index=False))


if __name__ == "__main__":
    main()
