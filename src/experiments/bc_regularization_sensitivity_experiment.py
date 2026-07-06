from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig
from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


BC_CONFIGS = {
    "fixed_1p0": {
        "display_name": "Fixed 1.0",
        "start": 1.0,
        "final": None,
    },
    "fixed_0p3": {
        "display_name": "Fixed 0.3",
        "start": 0.3,
        "final": None,
    },
    "fixed_0p1": {
        "display_name": "Fixed 0.1",
        "start": 0.1,
        "final": None,
    },
    "anneal_1p0_to_0": {
        "display_name": "Anneal 1.0->0",
        "start": 1.0,
        "final": 0.0,
    },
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
        description="Evaluate sensitivity to retained BC regularization strength."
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
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/bc_regularization_sensitivity_v1"),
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


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    aggregations = {metric: ["mean", "std"] for metric in METRICS}
    summary = frame.groupby(
        ["bc_config_name", "bc_display_name", "method", "category"], as_index=False
    ).agg(aggregations)
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    order = {name: index for index, name in enumerate(BC_CONFIGS)}
    summary["_order"] = summary["bc_config_name"].map(order).fillna(99)
    return summary.sort_values(["_order", "method"]).drop(columns=["_order"])


def write_compact_table(summary: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    for bc_name, group in summary.groupby("bc_config_name", sort=False):
        display_name = str(group["bc_display_name"].iloc[0])
        raw = group[group["method"] == "mappo_gat_bc"].iloc[0]
        shielded = group[group["method"] == "mappo_gat_bc_shielded"].iloc[0]
        local = group[group["method"] == "interference_local_search"].iloc[0]
        rows.append(
            {
                "bc_config": display_name,
                "raw_rate": float(raw["avg_sum_rate_mbps_mean"]),
                "raw_interf": float(raw["avg_interference_violation_rate_mean"]),
                "shield_rate": float(shielded["avg_sum_rate_mbps_mean"]),
                "shield_interf": float(
                    shielded["avg_interference_violation_rate_mean"]
                ),
                "shield_corr": float(shielded["avg_shield_correction_rate_mean"]),
                "local_rate": float(local["avg_sum_rate_mbps_mean"]),
                "local_interf": float(local["avg_interference_violation_rate_mean"]),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "bc_regularization_sensitivity_table.csv", index=False)
    table.to_latex(
        output_dir / "bc_regularization_sensitivity_table.tex",
        index=False,
        escape=True,
        na_rep="--",
        float_format="%.3f",
    )


def plot_sensitivity(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for method in ["mappo_gat_bc", "mappo_gat_bc_shielded"]:
        rows = summary[summary["method"] == method]
        axis.plot(
            rows["bc_display_name"],
            rows["avg_interference_violation_rate_mean"],
            marker="o",
            label=method,
        )
    axis.set_xlabel("BC regularization schedule")
    axis.set_ylabel("Interference violation")
    axis.set_title("BC regularization sensitivity")
    axis.legend(fontsize=8)
    axis.tick_params(axis="x", labelrotation=20)
    fig.savefig(output_dir / "bc_regularization_sensitivity.png", dpi=260)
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
    plot_sensitivity(summary, output_dir)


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
        "bc_configs": BC_CONFIGS,
        "methods": METHODS,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "episode_length": args.episode_length,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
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
    for bc_name, bc_config in BC_CONFIGS.items():
        display_name = str(bc_config["display_name"])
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
                            "bc_config_name": bc_name,
                            "bc_display_name": display_name,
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
                bc_regularization_coef=float(bc_config["start"]),
                bc_regularization_final_coef=bc_config["final"],
                bc_teacher="greedy_sinr",
            )
            trainer = MAPPOGATTrainer(env_config, algo_config, seed=seed, device=device)
            for row in trainer.train():
                train_rows.append(
                    {
                        "bc_config_name": bc_name,
                        "bc_display_name": display_name,
                        "method": "mappo_gat_bc",
                        "seed": seed,
                        **row,
                    }
                )
            for method, use_shield in [
                ("mappo_gat_bc", False),
                ("mappo_gat_bc_shielded", True),
            ]:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 20_000,
                    use_safety_shield=use_shield,
                    eval_env_config=env_config,
                    shield_config=shield_config,
                )
                for row in evaluated:
                    row["bc_config_name"] = bc_name
                    row["bc_display_name"] = display_name
                    row["method"] = method
                    row["seed"] = seed
                    row["category"] = "rl_shielded" if use_shield else "rl"
                eval_rows.extend(evaluated)
            flush_outputs(args.output_dir, eval_rows, train_rows)

    print("BC regularization sensitivity experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(
        pd.read_csv(
            args.output_dir / "bc_regularization_sensitivity_table.csv"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
