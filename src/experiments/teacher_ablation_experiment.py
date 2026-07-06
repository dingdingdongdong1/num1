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
from src.experiments.compare_algorithms import (
    plot_comparison,
    run_baseline_episode,
    summarize,
)
from src.utils.metrics import write_csv


BASELINES = ["interference_local_search", "greedy_sinr", "random_shielded"]
TEACHER_METHODS = [
    "mappo_gat_bc_greedy",
    "mappo_gat_bc_greedy_shielded",
    "mappo_gat_bc_local",
    "mappo_gat_bc_local_shielded",
    "mappo_gat_bc_mixed",
    "mappo_gat_bc_mixed_shielded",
]
TEACHER_BY_METHOD = {
    "mappo_gat_bc_greedy": "greedy_sinr",
    "mappo_gat_bc_local": "interference_local_search",
    "mappo_gat_bc_mixed": "mixed",
}
METRICS = [
    "avg_sum_rate_mbps",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_shield_correction_rate",
    "avg_queue_backlog_mbits",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare greedy, local-search, and mixed BC teachers for MAPPO-GAT."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=BASELINES + TEACHER_METHODS,
        help="Methods to evaluate.",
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
    parser.add_argument("--mixed-teacher-ratio", type=float, default=0.5)
    parser.add_argument("--teacher-max-passes", type=int, default=2)
    parser.add_argument("--teacher-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/teacher_ablation_v1")
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def base_method(method: str) -> str:
    return method.removesuffix("_shielded")


def is_shielded(method: str) -> bool:
    return method.endswith("_shielded")


def teacher_for_method(method: str) -> str:
    normalized = base_method(method)
    if normalized not in TEACHER_BY_METHOD:
        raise ValueError(f"unknown teacher method: {method}")
    return TEACHER_BY_METHOD[normalized]


def make_trainer(
    method: str,
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
    device: str,
) -> MAPPOGATTrainer:
    config = MAPPOGATConfig(
        episodes=args.train_episodes,
        hidden_dim=args.hidden_dim,
        bc_pretrain_episodes=args.bc_pretrain_episodes,
        learning_rate=1e-4,
        bc_regularization_coef=args.bc_regularization_coef,
        bc_teacher=teacher_for_method(method),
        mixed_teacher_ratio=args.mixed_teacher_ratio,
        teacher_max_passes=args.teacher_max_passes,
        teacher_violation_weight=args.teacher_violation_weight,
    )
    return MAPPOGATTrainer(env_config, config, seed=seed, device=device)


def add_method_metadata(row: Dict[str, object], method: str) -> Dict[str, object]:
    base = base_method(method)
    output = dict(row)
    output["teacher"] = TEACHER_BY_METHOD.get(base, "")
    output["method_family"] = base
    return output


def write_summary_by_teacher(eval_rows: List[Dict[str, object]], output_dir: Path) -> None:
    frame = pd.DataFrame(eval_rows)
    aggregations = {metric: ["mean", "std"] for metric in METRICS if metric in frame}
    summary = frame.groupby(
        ["method", "category", "method_family", "teacher"], as_index=False
    ).agg(aggregations)
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    summary = summary.sort_values("avg_sum_rate_mbps_mean", ascending=False)
    summary.to_csv(output_dir / "teacher_summary.csv", index=False, encoding="utf-8")


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, object]],
    train_rows: List[Dict[str, object]],
    make_plot: bool = False,
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    write_summary_by_teacher(eval_rows, output_dir)
    if make_plot:
        plot_comparison(summary, output_dir)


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
        "mixed_teacher_ratio": args.mixed_teacher_ratio,
        "teacher_max_passes": args.teacher_max_passes,
        "teacher_violation_weight": args.teacher_violation_weight,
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
    requested_teacher_methods = []

    for method in args.methods:
        if method in BASELINES:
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
                            "method_family": method,
                            "teacher": "",
                            "seed": seed,
                            "eval_episode": eval_episode,
                            **metrics,
                        }
                    )
            flush_outputs(args.output_dir, eval_rows, train_rows)
            continue
        if method not in TEACHER_METHODS:
            raise ValueError(f"unknown method: {method}")
        requested_teacher_methods.append(method)

    methods_by_base: Dict[str, List[str]] = {}
    for method in requested_teacher_methods:
        methods_by_base.setdefault(base_method(method), []).append(method)

    for base, variants in methods_by_base.items():
        for seed in args.seeds:
            trainer = make_trainer(base, env_config, args, seed, device)
            rows = trainer.train()
            for row in rows:
                train_rows.append(
                    add_method_metadata({"method": base, "seed": seed, **row}, base)
                )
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
                    row.update(add_method_metadata({}, method))
                eval_rows.extend(evaluated)
            flush_outputs(args.output_dir, eval_rows, train_rows)

    flush_outputs(args.output_dir, eval_rows, train_rows, make_plot=True)
    print("Teacher ablation complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
