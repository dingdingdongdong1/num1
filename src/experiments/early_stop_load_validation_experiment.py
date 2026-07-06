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
from src.utils.metrics import write_csv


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
        description="Validate full versus early-stop shield behavior across traffic loads."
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
        "--eval-arrival-lambdas",
        nargs="+",
        type=float,
        default=[3.0, 6.0, 9.0, 12.0],
    )
    parser.add_argument(
        "--shield-configs",
        nargs="+",
        choices=["full", "early"],
        default=["full", "early"],
    )
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/early_stop_load_validation_v1"),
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


def make_shield_config(name: str, args: argparse.Namespace) -> SafetyShieldConfig:
    return SafetyShieldConfig(
        max_passes=args.shield_max_passes,
        violation_weight=args.shield_violation_weight,
        switching_weight=args.shield_switching_weight,
        early_stop_no_violations=(name == "early"),
    )


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = frame.groupby(
        ["eval_arrival_lambda", "method", "category", "shield_config_name"],
        as_index=False,
    ).agg({metric: ["mean", "std"] for metric in METRICS})
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary.sort_values(["eval_arrival_lambda", "shield_config_name"])


def write_early_stop_table(summary: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    for arrival_lambda, group in summary.groupby("eval_arrival_lambda"):
        row: Dict[str, object] = {"eval_arrival_lambda": arrival_lambda}
        for shield_name in ["full", "early"]:
            selected = group[group["shield_config_name"] == shield_name]
            if selected.empty:
                continue
            item = selected.iloc[0]
            prefix = shield_name
            row[f"{prefix}_sum_rate_mbps"] = float(item["avg_sum_rate_mbps_mean"])
            row[f"{prefix}_interference_violation"] = float(
                item["avg_interference_violation_rate_mean"]
            )
            row[f"{prefix}_qos_violation"] = float(item["avg_qos_violation_rate_mean"])
            row[f"{prefix}_queue_backlog_mbits"] = float(
                item["avg_queue_backlog_mbits_mean"]
            )
            row[f"{prefix}_shield_correction"] = float(
                item["avg_shield_correction_rate_mean"]
            )
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("eval_arrival_lambda")
    table.to_csv(output_dir / "early_stop_load_table.csv", index=False)
    table.to_latex(
        output_dir / "early_stop_load_table.tex",
        index=False,
        escape=True,
        float_format="%.3f",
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
        "shield_configs": args.shield_configs,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "shield_max_passes": args.shield_max_passes,
        "shield_violation_weight": args.shield_violation_weight,
        "shield_switching_weight": args.shield_switching_weight,
        "device": device,
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, object]] = []
    train_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        train_config = make_env_config(args, args.train_arrival_lambda)
        algo_config = MAPPOGATConfig(
            episodes=args.train_episodes,
            bc_pretrain_episodes=args.bc_pretrain_episodes,
            bc_regularization_coef=args.bc_regularization_coef,
            learning_rate=1e-4,
        )
        trainer = MAPPOGATTrainer(train_config, algo_config, seed=seed, device=device)
        for row in trainer.train():
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})

        for arrival_lambda in args.eval_arrival_lambdas:
            eval_config = make_env_config(args, arrival_lambda)
            for shield_name in args.shield_configs:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 20_000 + int(100 * arrival_lambda),
                    use_safety_shield=True,
                    eval_env_config=eval_config,
                    shield_config=make_shield_config(shield_name, args),
                )
                for row in evaluated:
                    row["method"] = f"mappo_gat_bc_shield_{shield_name}"
                    row["category"] = "rl_shielded"
                    row["seed"] = seed
                    row["eval_arrival_lambda"] = arrival_lambda
                    row["shield_config_name"] = shield_name
                eval_rows.extend(evaluated)

    summary = summarize(eval_rows)
    write_csv(args.output_dir / "evaluation_metrics.csv", eval_rows)
    write_csv(args.output_dir / "training_metrics.csv", train_rows)
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    write_early_stop_table(summary, args.output_dir)

    print("Early-stop load validation complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(
        summary[
            [
                "eval_arrival_lambda",
                "shield_config_name",
                "avg_sum_rate_mbps_mean",
                "avg_interference_violation_rate_mean",
                "avg_qos_violation_rate_mean",
                "avg_queue_backlog_mbits_mean",
                "avg_shield_correction_rate_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
