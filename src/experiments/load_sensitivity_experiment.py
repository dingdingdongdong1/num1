from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import repair_actions
from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


BASELINES = [
    "random_shielded",
    "static_reuse",
    "greedy_sinr",
    "dsatur_coloring",
    "interference_local_search",
]
PROPOSED = ["mappo_gat_bc", "mappo_gat_bc_shielded"]
METRICS = [
    "avg_sum_rate_mbps",
    "avg_queue_backlog_mbits",
    "avg_jain_fairness",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_shield_correction_rate",
    "avg_reward",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate traffic-load sensitivity of MAPPO-GAT-BC."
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
    parser.add_argument("--train-arrival-lambda", type=float, default=6.0)
    parser.add_argument(
        "--eval-arrival-lambdas", nargs="+", type=float, default=[3.0, 6.0, 9.0, 12.0]
    )
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=10)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument(
        "--bc-teacher",
        choices=["greedy_sinr", "interference_local_search", "mixed"],
        default="greedy_sinr",
    )
    parser.add_argument("--mixed-teacher-ratio", type=float, default=0.5)
    parser.add_argument("--teacher-max-passes", type=int, default=2)
    parser.add_argument("--teacher-violation-weight", type=float, default=100.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/load_sensitivity_full_v1")
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def make_env_config(args: argparse.Namespace, arrival_lambda: float) -> SpectrumEnvConfig:
    return SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
        arrival_packets_lambda=arrival_lambda,
        initial_queue_packets_lambda=max(arrival_lambda, 1.0),
    )


def run_baseline_episode(
    method: str,
    env_config: SpectrumEnvConfig,
    env_seed: int,
    policy_seed: int,
) -> Dict[str, float]:
    base_method = method.removesuffix("_shielded")
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    policy = make_policy(base_method, seed=policy_seed)
    policy.reset()
    correction_rates = []
    step_metrics = []
    while True:
        actions = policy.act(observation, env)
        if method.endswith("_shielded"):
            proposed_actions = actions.copy()
            actions = repair_actions(env, actions)
            correction_rates.append(float((proposed_actions != actions).mean()))
        else:
            correction_rates.append(0.0)
        observation, reward, terminated, truncated, info = env.step(actions)
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = float(
        sum(correction_rates) / len(correction_rates)
    )
    return metrics


def summarize(rows: List[Dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = frame.groupby(
        ["eval_arrival_lambda", "method", "category"], as_index=False
    ).agg({metric: ["mean", "std"] for metric in METRICS})
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    return summary.sort_values(
        ["eval_arrival_lambda", "avg_sum_rate_mbps_mean"],
        ascending=[True, False],
    )


def plot_metric(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for method, rows in summary.groupby("method"):
        rows = rows.sort_values("eval_arrival_lambda")
        axis.errorbar(
            rows["eval_arrival_lambda"],
            rows[f"{metric}_mean"],
            yerr=rows[f"{metric}_std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=method,
        )
    axis.set_title(title)
    axis.set_xlabel("Traffic arrival rate (packets/slot/user)")
    axis.set_ylabel(ylabel)
    axis.legend(fontsize=8)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_results(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_metric(
        summary,
        "avg_sum_rate_mbps",
        "Traffic-load sensitivity: sum rate",
        "Mbps",
        output_dir / "load_sensitivity_sum_rate.png",
    )
    plot_metric(
        summary,
        "avg_qos_violation_rate",
        "Traffic-load sensitivity: QoS violation",
        "QoS violation rate",
        output_dir / "load_sensitivity_qos.png",
    )
    plot_metric(
        summary,
        "avg_shield_correction_rate",
        "Traffic-load sensitivity: shield correction",
        "Correction rate",
        output_dir / "load_sensitivity_shield_correction.png",
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "seeds": args.seeds,
        "num_cells": args.num_cells,
        "users_per_cell": args.users_per_cell,
        "num_channels": args.num_channels,
        "train_arrival_lambda": args.train_arrival_lambda,
        "eval_arrival_lambdas": args.eval_arrival_lambdas,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "bc_teacher": args.bc_teacher,
        "mixed_teacher_ratio": args.mixed_teacher_ratio,
        "teacher_max_passes": args.teacher_max_passes,
        "teacher_violation_weight": args.teacher_violation_weight,
        "device": device,
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, float]] = []
    train_rows: List[Dict[str, float]] = []
    for seed in args.seeds:
        train_config = make_env_config(args, args.train_arrival_lambda)
        algo_config = MAPPOGATConfig(
            episodes=args.train_episodes,
            bc_pretrain_episodes=args.bc_pretrain_episodes,
            bc_regularization_coef=args.bc_regularization_coef,
            bc_teacher=args.bc_teacher,
            mixed_teacher_ratio=args.mixed_teacher_ratio,
            teacher_max_passes=args.teacher_max_passes,
            teacher_violation_weight=args.teacher_violation_weight,
            learning_rate=1e-4,
        )
        trainer = MAPPOGATTrainer(train_config, algo_config, seed=seed, device=device)
        rows = trainer.train()
        for row in rows:
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})

        for arrival_lambda in args.eval_arrival_lambdas:
            eval_config = make_env_config(args, arrival_lambda)
            for method in BASELINES:
                for episode in range(args.eval_episodes):
                    metrics = run_baseline_episode(
                        method,
                        eval_config,
                        env_seed=seed + 10_000 + int(100 * arrival_lambda) + episode,
                        policy_seed=seed + episode,
                    )
                    eval_rows.append(
                        {
                            "method": method,
                            "category": "baseline",
                            "seed": seed,
                            "eval_episode": episode,
                            "eval_arrival_lambda": arrival_lambda,
                            **metrics,
                        }
                    )

            for method in PROPOSED:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 20_000 + int(100 * arrival_lambda),
                    use_safety_shield=method.endswith("_shielded"),
                    eval_env_config=eval_config,
                )
                for row in evaluated:
                    row["method"] = method
                    row["seed"] = seed
                    row["category"] = (
                        "rl_shielded" if method.endswith("_shielded") else "rl"
                    )
                    row["eval_arrival_lambda"] = arrival_lambda
                eval_rows.extend(evaluated)

    summary = summarize(eval_rows)
    write_csv(args.output_dir / "evaluation_metrics.csv", eval_rows)
    write_csv(args.output_dir / "training_metrics.csv", train_rows)
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    plot_results(summary, args.output_dir)

    print("Traffic-load sensitivity experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(
        summary[
            [
                "eval_arrival_lambda",
                "method",
                "avg_sum_rate_mbps_mean",
                "avg_qos_violation_rate_mean",
                "avg_shield_correction_rate_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
