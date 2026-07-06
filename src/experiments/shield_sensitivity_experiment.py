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
from src.envs import SpectrumEnvConfig
from src.utils.metrics import write_csv


RAW_SHIELDED_METRICS = [
    "avg_sum_rate_mbps",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_queue_backlog_mbits",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MAPPO-GAT-BC under a shield-parameter sensitivity grid."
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
        "--bc-teacher",
        choices=["greedy_sinr", "interference_local_search", "mixed"],
        default="greedy_sinr",
    )
    parser.add_argument("--mixed-teacher-ratio", type=float, default=0.5)
    parser.add_argument("--teacher-max-passes", type=int, default=2)
    parser.add_argument("--teacher-violation-weight", type=float, default=100.0)
    parser.add_argument(
        "--shield-max-passes",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Grid of shield repair-pass counts.",
    )
    parser.add_argument(
        "--shield-violation-weight",
        nargs="+",
        type=float,
        default=[50.0, 100.0, 200.0],
        help="Grid of shield violation penalty weights.",
    )
    parser.add_argument(
        "--shield-switching-weight",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.1],
        help="Grid of shield switching penalty weights.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/shield_sensitivity_v1")
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def make_trainer(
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
        bc_teacher=args.bc_teacher,
        mixed_teacher_ratio=args.mixed_teacher_ratio,
        teacher_max_passes=args.teacher_max_passes,
        teacher_violation_weight=args.teacher_violation_weight,
    )
    return MAPPOGATTrainer(env_config, config, seed=seed, device=device)


def combine_rows(
    raw_rows: List[Dict[str, float]],
    shielded_rows: List[Dict[str, float]],
    seed: int,
    shield_config: SafetyShieldConfig,
) -> List[Dict[str, float]]:
    rows = []
    for raw, shielded in zip(raw_rows, shielded_rows):
        output: Dict[str, float] = {
            "method": "mappo_gat_bc",
            "seed": seed,
            "eval_episode": int(raw["eval_episode"]),
            "shield_max_passes": shield_config.max_passes,
            "shield_violation_weight": shield_config.violation_weight,
            "shield_switching_weight": shield_config.switching_weight,
            "shield_correction_rate": float(shielded["avg_shield_correction_rate"]),
        }
        for metric in RAW_SHIELDED_METRICS:
            raw_value = float(raw[metric])
            shielded_value = float(shielded[metric])
            output[f"raw_{metric}"] = raw_value
            output[f"shielded_{metric}"] = shielded_value
            output[f"delta_{metric}"] = shielded_value - raw_value
        rows.append(output)
    return rows


def summarize(rows: List[Dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metric_columns = [
        column
        for column in frame.columns
        if column.startswith("raw_")
        or column.startswith("shielded_")
        or column.startswith("delta_")
        or column == "shield_correction_rate"
    ]
    summary = frame.groupby(
        ["shield_max_passes", "shield_violation_weight", "shield_switching_weight"],
        as_index=False,
    ).agg({column: ["mean", "std"] for column in metric_columns})
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    return summary.sort_values(
        [
            "shielded_avg_interference_violation_rate_mean",
            "shielded_avg_sum_rate_mbps_mean",
        ],
        ascending=[True, False],
    )


def format_switching(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def plot_heatmaps(summary: pd.DataFrame, output_dir: Path) -> None:
    specs = [
        (
            "shielded_avg_interference_violation_rate_mean",
            "Shielded interference violation",
            "shield_sensitivity_violation",
            "Reds",
        ),
        (
            "shield_correction_rate_mean",
            "Shield correction rate",
            "shield_sensitivity_correction",
            "Blues",
        ),
        (
            "shielded_avg_sum_rate_mbps_mean",
            "Shielded sum rate",
            "shield_sensitivity_sum_rate",
            "Greens",
        ),
    ]
    for switching_weight, rows in summary.groupby("shield_switching_weight"):
        for metric, title, stem, cmap in specs:
            if metric not in rows:
                continue
            pivot = rows.pivot(
                index="shield_max_passes",
                columns="shield_violation_weight",
                values=metric,
            ).sort_index(ascending=True)
            fig, axis = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)
            image = axis.imshow(pivot.to_numpy(), cmap=cmap, aspect="auto")
            axis.set_title(f"{title}, switching={switching_weight:g}")
            axis.set_xlabel("Violation weight")
            axis.set_ylabel("Max passes")
            axis.set_xticks(range(len(pivot.columns)))
            axis.set_xticklabels([f"{value:g}" for value in pivot.columns])
            axis.set_yticks(range(len(pivot.index)))
            axis.set_yticklabels([str(value) for value in pivot.index])
            for row_idx, pass_value in enumerate(pivot.index):
                for col_idx, weight in enumerate(pivot.columns):
                    value = pivot.loc[pass_value, weight]
                    axis.text(
                        col_idx,
                        row_idx,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
            fig.colorbar(image, ax=axis)
            fig.savefig(
                output_dir / f"{stem}_sw{format_switching(float(switching_weight))}.png",
                dpi=300,
            )
            plt.close(fig)


def flush_outputs(output_dir: Path, eval_rows: List[Dict[str, float]]) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    plot_heatmaps(summary, output_dir)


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
    run_config = {
        "seeds": args.seeds,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "bc_teacher": args.bc_teacher,
        "mixed_teacher_ratio": args.mixed_teacher_ratio,
        "teacher_max_passes": args.teacher_max_passes,
        "teacher_violation_weight": args.teacher_violation_weight,
        "shield_max_passes": args.shield_max_passes,
        "shield_violation_weight": args.shield_violation_weight,
        "shield_switching_weight": args.shield_switching_weight,
        "device": device,
        "env_config": env_config.to_dict(),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, float]] = []
    train_rows: List[Dict[str, float]] = []
    for seed in args.seeds:
        trainer = make_trainer(env_config, args, seed, device)
        for row in trainer.train():
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})
        raw_rows = trainer.evaluate(
            episodes=args.eval_episodes,
            seed=seed + 20_000,
            use_safety_shield=False,
        )
        for max_passes in args.shield_max_passes:
            for violation_weight in args.shield_violation_weight:
                for switching_weight in args.shield_switching_weight:
                    shield_config = SafetyShieldConfig(
                        max_passes=max_passes,
                        violation_weight=violation_weight,
                        switching_weight=switching_weight,
                    )
                    shielded_rows = trainer.evaluate(
                        episodes=args.eval_episodes,
                        seed=seed + 20_000,
                        use_safety_shield=True,
                        shield_config=shield_config,
                    )
                    eval_rows.extend(
                        combine_rows(raw_rows, shielded_rows, seed, shield_config)
                    )
        flush_outputs(args.output_dir, eval_rows)

    write_csv(args.output_dir / "training_metrics.csv", train_rows)
    flush_outputs(args.output_dir, eval_rows)
    print("Shield sensitivity complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
