from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, write_csv


METRICS = [
    "avg_sum_rate_mbps",
    "avg_queue_backlog_mbits",
    "avg_jain_fairness",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_switching_rate",
    "avg_shield_correction_rate",
    "avg_actor_ms",
    "avg_shield_ms",
    "avg_total_decision_ms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate low-budget shield variants and decision-time bottlenecks."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument(
        "--shield-configs",
        nargs="+",
        choices=[
            "full",
            "early",
            "top2",
            "top2_early",
            "top2_violating_early",
            "top1_violating_early",
        ],
        default=["full", "early", "top2", "top2_early", "top2_violating_early"],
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
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/shield_bottleneck_v1"),
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def sync_if_needed(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(device: str, fn) -> tuple[object, float]:
    sync_if_needed(device)
    start = time.perf_counter()
    output = fn()
    sync_if_needed(device)
    return output, (time.perf_counter() - start) * 1000.0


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
        bc_teacher="greedy_sinr",
    )
    return MAPPOGATTrainer(env_config, config, seed=seed, device=device)


def shield_config_from_name(name: str, args: argparse.Namespace) -> SafetyShieldConfig:
    candidate_limit = None
    repair_only_violating = False
    early_stop = False
    if name in {"early", "top2_early", "top2_violating_early", "top1_violating_early"}:
        early_stop = True
    if name in {"top2", "top2_early", "top2_violating_early"}:
        candidate_limit = 2
    if name == "top1_violating_early":
        candidate_limit = 1
    if name in {"top2_violating_early", "top1_violating_early"}:
        repair_only_violating = True
    return SafetyShieldConfig(
        max_passes=args.shield_max_passes,
        violation_weight=args.shield_violation_weight,
        switching_weight=args.shield_switching_weight,
        candidate_limit=candidate_limit,
        repair_only_violating=repair_only_violating,
        early_stop_no_violations=early_stop,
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


def evaluate_shield_config(
    trainer: MAPPOGATTrainer,
    shield_name: str,
    shield_config: SafetyShieldConfig,
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
    device: str,
) -> List[Dict[str, object]]:
    rows = []
    trainer.model.eval()
    for eval_episode in range(args.eval_episodes):
        env_seed = seed + 20_000 + eval_episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        step_metrics = []
        correction_rates = []
        actor_times = []
        shield_times = []
        total_times = []

        while True:
            proposed_actions, actor_ms = timed_call(
                device, lambda: actor_actions(trainer, observation, env)
            )
            actions, shield_ms = timed_call(
                "cpu", lambda: repair_actions(env, proposed_actions, shield_config)
            )
            correction_rates.append(float(np.mean(proposed_actions != actions)))
            observation, _, terminated, truncated, info = env.step(actions)
            step_metrics.append(info)
            actor_times.append(actor_ms)
            shield_times.append(shield_ms)
            total_times.append(actor_ms + shield_ms)
            if terminated or truncated:
                break

        metrics = average_step_metrics(step_metrics)
        rows.append(
            {
                "method": f"mappo_gat_bc_shield_{shield_name}",
                "category": "shield_bottleneck",
                "shield_config_name": shield_name,
                "seed": seed,
                "eval_episode": eval_episode,
                "shield_candidate_limit": shield_config.candidate_limit or 0,
                "shield_repair_only_violating": shield_config.repair_only_violating,
                "shield_early_stop_no_violations": shield_config.early_stop_no_violations,
                **metrics,
                "avg_shield_correction_rate": float(np.mean(correction_rates)),
                "avg_actor_ms": float(np.mean(actor_times)),
                "avg_shield_ms": float(np.mean(shield_times)),
                "avg_total_decision_ms": float(np.mean(total_times)),
            }
        )
    trainer.model.train()
    return rows


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = frame.groupby(
        [
            "method",
            "category",
            "shield_config_name",
            "shield_candidate_limit",
            "shield_repair_only_violating",
            "shield_early_stop_no_violations",
        ],
        as_index=False,
    ).agg({column: ["mean", "std"] for column in METRICS if column in frame.columns})
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary.sort_values(
        ["avg_interference_violation_rate_mean", "avg_total_decision_ms_mean"],
        ascending=[True, True],
    )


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
    run_config = {
        "seeds": args.seeds,
        "shield_configs": args.shield_configs,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "shield_max_passes": args.shield_max_passes,
        "shield_violation_weight": args.shield_violation_weight,
        "shield_switching_weight": args.shield_switching_weight,
        "device": device,
        "env_config": env_config.to_dict(),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    eval_rows: List[Dict[str, object]] = []
    train_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        trainer = make_trainer(env_config, args, seed, device)
        for row in trainer.train():
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})
        for shield_name in args.shield_configs:
            eval_rows.extend(
                evaluate_shield_config(
                    trainer,
                    shield_name,
                    shield_config_from_name(shield_name, args),
                    env_config,
                    args,
                    seed,
                    device,
                )
            )
            flush_outputs(args.output_dir, eval_rows, train_rows)

    flush_outputs(args.output_dir, eval_rows, train_rows)
    print("Shield bottleneck experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
