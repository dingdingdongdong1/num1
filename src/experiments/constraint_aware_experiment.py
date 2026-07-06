from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig
from src.envs import SpectrumEnvConfig
from src.experiments.compare_algorithms import run_baseline_episode
from src.utils.metrics import write_csv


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
        description="Compare standard and constraint-aware MAPPO-GAT-BC variants."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "greedy_sinr",
            "interference_local_search",
            "mappo_gat_bc",
            "mappo_gat_bc_shielded",
            "mappo_gat_bc_lagrangian",
            "mappo_gat_bc_lagrangian_shielded",
        ],
        default=[
            "greedy_sinr",
            "interference_local_search",
            "mappo_gat_bc",
            "mappo_gat_bc_shielded",
            "mappo_gat_bc_lagrangian",
            "mappo_gat_bc_lagrangian_shielded",
        ],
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
    parser.add_argument("--interference-target", type=float, default=0.08)
    parser.add_argument("--qos-target", type=float, default=0.005)
    parser.add_argument("--lagrangian-lr", type=float, default=0.1)
    parser.add_argument("--lagrangian-max", type=float, default=20.0)
    parser.add_argument("--constraint-reward-scale", type=float, default=1.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/constraint_aware_v1"),
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def is_shielded(method: str) -> bool:
    return method.endswith("_shielded")


def trainer_family(method: str) -> str:
    base = method.removesuffix("_shielded")
    if base == "mappo_gat_bc_lagrangian":
        return "mappo_gat_bc_lagrangian"
    if base == "mappo_gat_bc":
        return "mappo_gat_bc"
    raise ValueError(f"not an RL trainer method: {method}")


def make_config(args: argparse.Namespace, lagrangian: bool) -> MAPPOGATConfig:
    return MAPPOGATConfig(
        episodes=args.train_episodes,
        hidden_dim=args.hidden_dim,
        bc_pretrain_episodes=args.bc_pretrain_episodes,
        learning_rate=1e-4,
        bc_regularization_coef=args.bc_regularization_coef,
        bc_teacher="greedy_sinr",
        use_lagrangian_constraints=lagrangian,
        interference_constraint_target=args.interference_target,
        qos_constraint_target=args.qos_target,
        lagrangian_lr=args.lagrangian_lr,
        lagrangian_max=args.lagrangian_max,
        constraint_reward_scale=args.constraint_reward_scale,
    )


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metric_columns = [metric for metric in METRICS if metric in frame.columns]
    summary = frame.groupby(["method", "category"], as_index=False).agg(
        {column: ["mean", "std"] for column in metric_columns}
    )
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary.sort_values("avg_sum_rate_mbps_mean", ascending=False)


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, object]],
    train_rows: List[Dict[str, object]],
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    summarize(eval_rows).to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env_config = SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
    )
    shield_config = SafetyShieldConfig(
        max_passes=args.shield_max_passes,
        violation_weight=args.shield_violation_weight,
        switching_weight=args.shield_switching_weight,
    )
    run_config = {
        "methods": args.methods,
        "seeds": args.seeds,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "interference_target": args.interference_target,
        "qos_target": args.qos_target,
        "lagrangian_lr": args.lagrangian_lr,
        "lagrangian_max": args.lagrangian_max,
        "constraint_reward_scale": args.constraint_reward_scale,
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

    for method in args.methods:
        if method in {"greedy_sinr", "interference_local_search"}:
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
            flush_outputs(args.output_dir, eval_rows, train_rows)

    requested_rl = [method for method in args.methods if method.startswith("mappo_gat")]
    by_family: Dict[str, List[str]] = {}
    for method in requested_rl:
        by_family.setdefault(trainer_family(method), []).append(method)

    for family, variants in by_family.items():
        lagrangian = family == "mappo_gat_bc_lagrangian"
        for seed in args.seeds:
            trainer = MAPPOGATTrainer(
                env_config,
                make_config(args, lagrangian=lagrangian),
                seed=seed,
                device=device,
            )
            for row in trainer.train():
                train_rows.append({"method": family, "seed": seed, **row})
            for method in variants:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 20_000,
                    use_safety_shield=is_shielded(method),
                    shield_config=shield_config,
                )
                for row in evaluated:
                    row["method"] = method
                    row["seed"] = seed
                    row["category"] = "rl_shielded" if is_shielded(method) else "rl"
                    row["lagrangian"] = lagrangian
                eval_rows.extend(evaluated)
            flush_outputs(args.output_dir, eval_rows, train_rows)

    flush_outputs(args.output_dir, eval_rows, train_rows)
    print("Constraint-aware experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
