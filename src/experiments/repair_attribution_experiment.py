from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import InterferenceLocalSearchPolicy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.envs.spectrum_env import dbm_to_watt
from src.utils.metrics import write_csv


ATTRIBUTION_METRICS = [
    "repair_rate",
    "num_repaired_actions",
    "estimated_sum_rate_delta_mbps",
    "estimated_interference_violation_delta",
    "estimated_qos_violation_delta",
    "estimated_interference_severity_delta_db",
    "estimated_repair_objective_delta",
    "objective_delta_per_repaired_action",
    "severity_delta_per_repaired_action_db",
    "raw_local_search_agreement",
    "repaired_local_search_agreement",
    "raw_shield_agreement",
    "executed_sum_rate_mbps",
    "executed_interference_violation_rate",
    "executed_qos_violation_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure utility-level repair attribution for shielded MAPPO-GAT-BC."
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
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/repair_attribution_v1"),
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


def estimate_action_metrics(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
) -> Dict[str, float]:
    cfg = env.config
    estimate = env.estimate_rates_for_actions(actions)
    rates_bps = np.asarray(estimate["rates_bps"], dtype=float)
    interference_watt = np.asarray(estimate["interference_watt"], dtype=float)
    threshold_watt = dbm_to_watt(cfg.interference_threshold_dbm)
    active_cells = env.queues_bits.sum(axis=1) > 0
    interference_violation = interference_watt > threshold_watt
    qos_violation = (rates_bps < cfg.min_qos_rate_bps) & active_cells
    severity_db = np.maximum(
        0.0,
        10.0 * np.log10(np.maximum(interference_watt, 1e-30) / threshold_watt),
    )
    switching_rate = float(np.mean(np.asarray(actions, dtype=int) != env.last_actions))
    sum_rate_mbps = float(np.sum(rates_bps) / 1e6)
    interference_violation_rate = float(np.mean(interference_violation))
    qos_violation_rate = float(np.mean(qos_violation))
    objective = (
        sum_rate_mbps
        - cfg.interference_penalty * interference_violation_rate
        - cfg.qos_penalty * qos_violation_rate
        - cfg.switching_penalty * switching_rate
    )
    return {
        "sum_rate_mbps": sum_rate_mbps,
        "interference_violation_rate": interference_violation_rate,
        "qos_violation_rate": qos_violation_rate,
        "interference_severity_db": float(np.mean(severity_db)),
        "switching_rate": switching_rate,
        "repair_objective": float(objective),
    }


def delta_metrics(
    raw: Dict[str, float],
    repaired: Dict[str, float],
    num_repaired: int,
) -> Dict[str, float]:
    objective_delta = repaired["repair_objective"] - raw["repair_objective"]
    severity_delta = repaired["interference_severity_db"] - raw["interference_severity_db"]
    return {
        "estimated_sum_rate_delta_mbps": repaired["sum_rate_mbps"] - raw["sum_rate_mbps"],
        "estimated_interference_violation_delta": repaired[
            "interference_violation_rate"
        ]
        - raw["interference_violation_rate"],
        "estimated_qos_violation_delta": repaired["qos_violation_rate"]
        - raw["qos_violation_rate"],
        "estimated_interference_severity_delta_db": severity_delta,
        "estimated_repair_objective_delta": objective_delta,
        "objective_delta_per_repaired_action": objective_delta / num_repaired
        if num_repaired
        else 0.0,
        "severity_delta_per_repaired_action_db": severity_delta / num_repaired
        if num_repaired
        else 0.0,
    }


def evaluate_seed(
    trainer: MAPPOGATTrainer,
    env_config: SpectrumEnvConfig,
    shield_config: SafetyShieldConfig,
    args: argparse.Namespace,
    seed: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    local_search = InterferenceLocalSearchPolicy()
    trainer.model.eval()
    for eval_episode in range(args.eval_episodes):
        env_seed = seed + 30_000 + eval_episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        step = 0
        while True:
            raw_actions = actor_actions(trainer, observation, env)
            repaired_actions = repair_actions(env, raw_actions, shield_config)
            local_actions = local_search.act(observation, env)
            num_repaired = int(np.sum(raw_actions != repaired_actions))
            raw_estimate = estimate_action_metrics(env, raw_actions)
            repaired_estimate = estimate_action_metrics(env, repaired_actions)
            deltas = delta_metrics(raw_estimate, repaired_estimate, num_repaired)
            observation, _, terminated, truncated, info = env.step(repaired_actions)
            rows.append(
                {
                    "seed": seed,
                    "eval_episode": eval_episode,
                    "step": step,
                    "repair_rate": float(num_repaired / env_config.num_cells),
                    "num_repaired_actions": num_repaired,
                    "raw_local_search_agreement": float(
                        np.mean(raw_actions == local_actions)
                    ),
                    "repaired_local_search_agreement": float(
                        np.mean(repaired_actions == local_actions)
                    ),
                    "raw_shield_agreement": float(np.mean(raw_actions == repaired_actions)),
                    "executed_sum_rate_mbps": float(info["sum_rate_mbps"]),
                    "executed_interference_violation_rate": float(
                        info["interference_violation_rate"]
                    ),
                    "executed_qos_violation_rate": float(info["qos_violation_rate"]),
                    **{f"raw_{key}": value for key, value in raw_estimate.items()},
                    **{
                        f"repaired_{key}": value
                        for key, value in repaired_estimate.items()
                    },
                    **deltas,
                }
            )
            step += 1
            if terminated or truncated:
                break
    trainer.model.train()
    return rows


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    seed_level = frame.groupby("seed", as_index=False)[ATTRIBUTION_METRICS].mean()
    summary = seed_level[ATTRIBUTION_METRICS].agg(["mean", "std"]).T.reset_index()
    summary.columns = ["metric", "mean", "std"]
    summary["n_seeds"] = int(seed_level["seed"].nunique())
    return summary


def write_compact_table(summary: pd.DataFrame, output_dir: Path) -> None:
    selected = summary[
        summary["metric"].isin(
            [
                "repair_rate",
                "estimated_repair_objective_delta",
                "estimated_sum_rate_delta_mbps",
                "estimated_interference_violation_delta",
                "estimated_interference_severity_delta_db",
                "objective_delta_per_repaired_action",
                "raw_local_search_agreement",
                "repaired_local_search_agreement",
            ]
        )
    ].copy()
    selected.to_csv(output_dir / "repair_attribution_table.csv", index=False)
    selected.to_latex(
        output_dir / "repair_attribution_table.tex",
        index=False,
        escape=True,
        float_format="%.4f",
    )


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
    config = {
        "seeds": args.seeds,
        "num_cells": args.num_cells,
        "users_per_cell": args.users_per_cell,
        "num_channels": args.num_channels,
        "arrival_lambda": args.arrival_lambda,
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
        json.dump(config, handle, indent=2)

    attribution_rows: List[Dict[str, object]] = []
    train_rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        algo_config = MAPPOGATConfig(
            episodes=args.train_episodes,
            bc_pretrain_episodes=args.bc_pretrain_episodes,
            bc_regularization_coef=args.bc_regularization_coef,
            learning_rate=1e-4,
        )
        trainer = MAPPOGATTrainer(env_config, algo_config, seed=seed, device=device)
        for row in trainer.train():
            train_rows.append({"method": "mappo_gat_bc", "seed": seed, **row})
        attribution_rows.extend(
            evaluate_seed(trainer, env_config, shield_config, args, seed)
        )
        write_csv(args.output_dir / "attribution_metrics.csv", attribution_rows)
        write_csv(args.output_dir / "training_metrics.csv", train_rows)
        summary = summarize(attribution_rows)
        summary.to_csv(args.output_dir / "summary.csv", index=False)
        write_compact_table(summary, args.output_dir)

    print("Repair-attribution diagnostic complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(pd.read_csv(args.output_dir / "repair_attribution_table.csv").to_string(index=False))


if __name__ == "__main__":
    main()
