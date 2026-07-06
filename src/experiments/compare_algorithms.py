from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.algorithms import (
    IndependentDQNTrainer,
    IndependentPPOTrainer,
    MAPPOGATTrainer,
)
from src.algorithms.independent_dqn import IndependentDQNConfig
from src.algorithms.independent_ppo import IndependentPPOConfig
from src.algorithms.mappo_gat import MAPPOGATConfig
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


BASELINE_METHODS = [
    "random",
    "static_reuse",
    "greedy_sinr",
    "random_shielded",
    "static_reuse_shielded",
    "greedy_sinr_shielded",
    "dsatur_coloring",
    "dsatur_coloring_shielded",
    "interference_local_search",
    "interference_local_search_shielded",
]
RL_METHODS = [
    "independent_dqn",
    "independent_ppo",
    "mappo_gat",
    "independent_dqn_shielded",
    "independent_ppo_shielded",
    "mappo_gat_shielded",
    "mappo_gat_bc",
    "mappo_gat_bc_shielded",
    "mappo_gat_bc_greedy",
    "mappo_gat_bc_greedy_shielded",
    "mappo_gat_bc_local",
    "mappo_gat_bc_local_shielded",
    "mappo_gat_bc_mixed",
    "mappo_gat_bc_mixed_shielded",
]
METRICS = [
    "avg_sum_rate_mbps",
    "avg_queue_backlog_mbits",
    "avg_jain_fairness",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_switching_rate",
    "avg_shield_correction_rate",
    "avg_reward",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unified multi-seed comparison for baselines and RL methods."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=BASELINE_METHODS + RL_METHODS,
        help="Methods to compare.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument(
        "--mixed-teacher-ratio",
        type=float,
        default=0.5,
        help="Probability of using the local-search teacher for mixed BC samples.",
    )
    parser.add_argument("--teacher-max-passes", type=int, default=2)
    parser.add_argument("--teacher-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/comparison")
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def run_baseline_episode(
    method: str,
    env_config: SpectrumEnvConfig,
    env_seed: int,
    policy_seed: int,
    shield_config: SafetyShieldConfig | None = None,
) -> Dict[str, float]:
    env = MultiCellSpectrumEnv(env_config, seed=env_seed)
    observation = env.reset(seed=env_seed)
    base_method = base_baseline_method(method)
    policy = make_policy(base_method, seed=policy_seed)
    policy.reset()
    step_metrics = []
    correction_rates = []
    while True:
        actions = policy.act(observation, env)
        if is_shielded_method(method):
            proposed_actions = actions.copy()
            actions = repair_actions(env, actions, shield_config)
            correction_rates.append(float((proposed_actions != actions).mean()))
        else:
            correction_rates.append(0.0)
        observation, reward, terminated, truncated, info = env.step(actions)
        step_metrics.append(info)
        if terminated or truncated:
            break
    metrics = average_step_metrics(step_metrics)
    metrics["avg_shield_correction_rate"] = float(sum(correction_rates) / len(correction_rates))
    return metrics


def base_baseline_method(method: str) -> str:
    return method.removesuffix("_shielded")


def make_trainer(
    method: str,
    env_config: SpectrumEnvConfig,
    train_episodes: int,
    hidden_dim: int,
    seed: int,
    device: str,
    bc_pretrain_episodes: int,
    bc_regularization_coef: float,
    mixed_teacher_ratio: float,
    teacher_max_passes: int,
    teacher_violation_weight: float,
):
    method = base_rl_method(method)
    if method == "independent_dqn":
        config = IndependentDQNConfig(episodes=train_episodes, hidden_dim=hidden_dim)
        return IndependentDQNTrainer(env_config, config, seed, device), config
    if method == "independent_ppo":
        config = IndependentPPOConfig(episodes=train_episodes, hidden_dim=hidden_dim)
        return IndependentPPOTrainer(env_config, config, seed, device), config
    if method == "mappo_gat":
        config = MAPPOGATConfig(episodes=train_episodes, hidden_dim=hidden_dim)
        return MAPPOGATTrainer(env_config, config, seed, device), config
    if method in MAPPO_GAT_BC_METHODS:
        config = MAPPOGATConfig(
            episodes=train_episodes,
            hidden_dim=hidden_dim,
            bc_pretrain_episodes=bc_pretrain_episodes,
            learning_rate=1e-4,
            bc_regularization_coef=bc_regularization_coef,
            bc_teacher=bc_teacher_for_method(method),
            mixed_teacher_ratio=mixed_teacher_ratio,
            teacher_max_passes=teacher_max_passes,
            teacher_violation_weight=teacher_violation_weight,
        )
        return MAPPOGATTrainer(env_config, config, seed, device), config
    raise ValueError(f"unknown RL method: {method}")


MAPPO_GAT_BC_METHODS = {
    "mappo_gat_bc",
    "mappo_gat_bc_greedy",
    "mappo_gat_bc_local",
    "mappo_gat_bc_mixed",
}


def bc_teacher_for_method(method: str) -> str:
    if method in {"mappo_gat_bc", "mappo_gat_bc_greedy"}:
        return "greedy_sinr"
    if method == "mappo_gat_bc_local":
        return "interference_local_search"
    if method == "mappo_gat_bc_mixed":
        return "mixed"
    raise ValueError(f"unknown BC teacher method: {method}")


def base_rl_method(method: str) -> str:
    return method.removesuffix("_shielded")


def is_shielded_method(method: str) -> bool:
    return method.endswith("_shielded")


def summarize(eval_rows: List[Dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(eval_rows)
    aggregations = {metric: ["mean", "std"] for metric in METRICS}
    summary = frame.groupby(["method", "category"], as_index=False).agg(aggregations)
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    return summary.sort_values("avg_sum_rate_mbps_mean", ascending=False)


def plot_comparison(summary: pd.DataFrame, output_dir: Path) -> None:
    summary = summary.sort_values("avg_sum_rate_mbps_mean", ascending=False)
    methods = summary["method"].tolist()
    colors = [
        "#4f8f5f"
        if category == "rl"
        else "#2f6f9f"
        if category == "rl_shielded"
        else "#6f7f8f"
        for category in summary["category"].tolist()
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    plot_specs = [
        ("avg_sum_rate_mbps", "Sum rate", "Mbps", None),
        ("avg_jain_fairness", "Jain fairness", "", (0.0, 1.05)),
        (
            "avg_interference_violation_rate",
            "Interference violation rate",
            "",
            (0.0, 1.05),
        ),
        ("avg_qos_violation_rate", "QoS violation rate", "", (0.0, 1.05)),
    ]
    for axis, (metric, title, ylabel, ylim) in zip(axes.ravel(), plot_specs):
        means = summary[f"{metric}_mean"].to_numpy()
        errors = summary[f"{metric}_std"].fillna(0.0).to_numpy()
        axis.bar(methods, means, yerr=errors, color=colors, capsize=3)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=25)
        if ylim:
            axis.set_ylim(*ylim)

    fig.savefig(output_dir / "unified_comparison.png", dpi=220)
    plt.close(fig)


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, float]],
    train_rows: List[Dict[str, float]],
    make_plot: bool = False,
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    if make_plot:
        plot_comparison(summary, output_dir)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    shield_config = SafetyShieldConfig(
        max_passes=args.shield_max_passes,
        violation_weight=args.shield_violation_weight,
        switching_weight=args.shield_switching_weight,
    )
    env_config = SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
    )
    run_config = {
        "methods": args.methods,
        "seeds": args.seeds,
        "train_episodes": args.train_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "mixed_teacher_ratio": args.mixed_teacher_ratio,
        "teacher_max_passes": args.teacher_max_passes,
        "teacher_violation_weight": args.teacher_violation_weight,
        "shield_config": {
            "max_passes": args.shield_max_passes,
            "violation_weight": args.shield_violation_weight,
            "switching_weight": args.shield_switching_weight,
        },
        "eval_episodes": args.eval_episodes,
        "device": device,
        "env_config": env_config.to_dict(),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, float]] = []
    train_rows: List[Dict[str, float]] = []
    requested_rl_methods = []
    for method in args.methods:
        if method in BASELINE_METHODS:
            for seed in args.seeds:
                for eval_episode in range(args.eval_episodes):
                    metrics = run_baseline_episode(
                        method,
                        env_config,
                        env_seed=seed + 10_000 + eval_episode,
                        policy_seed=seed + eval_episode,
                        shield_config=shield_config,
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
            flush_outputs(output_dir, eval_rows, train_rows)
            continue

        if method not in RL_METHODS:
            raise ValueError(f"unknown method: {method}")
        requested_rl_methods.append(method)

    rl_methods_by_base: Dict[str, List[str]] = {}
    for method in requested_rl_methods:
        rl_methods_by_base.setdefault(base_rl_method(method), []).append(method)

    for base_method, requested_variants in rl_methods_by_base.items():
        for seed in args.seeds:
            trainer, algo_config = make_trainer(
                base_method,
                env_config,
                args.train_episodes,
                args.hidden_dim,
                seed,
                device,
                args.bc_pretrain_episodes,
                args.bc_regularization_coef,
                args.mixed_teacher_ratio,
                args.teacher_max_passes,
                args.teacher_violation_weight,
            )
            rows = trainer.train()
            for row in rows:
                train_rows.append({"method": base_method, "seed": seed, **row})
            for method in requested_variants:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 20_000,
                    use_safety_shield=is_shielded_method(method),
                    shield_config=shield_config,
                )
                for row in evaluated:
                    row["method"] = method
                    row["seed"] = seed
                    row["category"] = (
                        "rl_shielded" if is_shielded_method(method) else "rl"
                    )
                eval_rows.extend(evaluated)
            flush_outputs(output_dir, eval_rows, train_rows)

    summary = summarize(eval_rows)
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    plot_comparison(summary, output_dir)

    print("Unified comparison complete.")
    print(f"Output directory: {output_dir.resolve()}")
    print(
        summary[
            [
                "method",
                "category",
                "avg_sum_rate_mbps_mean",
                "avg_jain_fairness_mean",
                "avg_interference_violation_rate_mean",
                "avg_qos_violation_rate_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
