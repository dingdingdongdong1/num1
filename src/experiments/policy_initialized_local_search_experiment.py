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
from src.baselines.policies import (
    GreedySinrPolicy,
    initial_actions_for_strategy,
    refine_interference_local_search,
)
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.envs.spectrum_env import dbm_to_watt
from src.utils.metrics import average_step_metrics, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local search initialized by learned and heuristic policies."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument(
        "--initializers",
        nargs="+",
        choices=["last", "random", "greedy_sinr", "actor"],
        default=["last", "random", "greedy_sinr", "actor"],
    )
    parser.add_argument("--local-search-passes", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--local-search-violation-weight", type=float, default=100.0)
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--bc-regularization-coef", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/policy_initialized_local_search_v1"),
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


def initial_actions(
    initializer: str,
    trainer: MAPPOGATTrainer,
    observation: Dict[str, object],
    env: MultiCellSpectrumEnv,
    rng: np.random.Generator,
    device: str,
) -> tuple[np.ndarray, float]:
    if initializer == "actor":
        actions, elapsed_ms = timed_call(device, lambda: actor_actions(trainer, observation, env))
        return np.asarray(actions, dtype=int), elapsed_ms
    if initializer == "greedy_sinr":
        policy = GreedySinrPolicy()
        actions, elapsed_ms = timed_call("cpu", lambda: policy.act(observation, env))
        return np.asarray(actions, dtype=int), elapsed_ms
    actions, elapsed_ms = timed_call(
        "cpu",
        lambda: initial_actions_for_strategy(initializer, observation, env, rng),
    )
    return np.asarray(actions, dtype=int), elapsed_ms


def estimated_action_metrics(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
) -> Dict[str, float]:
    estimate = env.estimate_rates_for_actions(actions)
    threshold = dbm_to_watt(env.config.interference_threshold_dbm)
    return {
        "estimated_sum_rate_mbps": float(estimate["sum_rate_mbps"]),
        "estimated_interference_violation_rate": float(
            np.mean(estimate["interference_watt"] > threshold)
        ),
    }


def evaluate_initializer(
    trainer: MAPPOGATTrainer,
    initializer: str,
    max_passes: int,
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
    device: str,
) -> List[Dict[str, object]]:
    rows = []
    for eval_episode in range(args.eval_episodes):
        env_seed = seed + 20_000 + eval_episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        rng = np.random.default_rng(seed + 30_000 + eval_episode)
        step_metrics = []
        init_estimates = []
        final_estimates = []
        initializer_times = []
        refinement_times = []
        total_times = []
        replacement_counts = []
        change_rates = []
        passes_used = []

        while True:
            init_actions, init_ms = initial_actions(
                initializer, trainer, observation, env, rng, device
            )
            initial_estimate = estimated_action_metrics(env, init_actions)
            (actions, diagnostics), refine_ms = timed_call(
                "cpu",
                lambda: refine_interference_local_search(
                    env,
                    observation,
                    init_actions,
                    max_passes=max_passes,
                    violation_weight=args.local_search_violation_weight,
                ),
            )
            final_estimate = estimated_action_metrics(env, actions)
            observation, _, terminated, truncated, info = env.step(actions)

            step_metrics.append(info)
            init_estimates.append(initial_estimate)
            final_estimates.append(final_estimate)
            initializer_times.append(init_ms)
            refinement_times.append(refine_ms)
            total_times.append(init_ms + refine_ms)
            replacement_counts.append(float(diagnostics["local_search_replacements"]))
            change_rates.append(float(diagnostics["local_search_change_rate"]))
            passes_used.append(float(diagnostics["local_search_passes_used"]))
            if terminated or truncated:
                break

        metrics = average_step_metrics(step_metrics)
        rows.append(
            {
                "method": f"{initializer}_init_local_search_p{max_passes}",
                "category": "actor_initialized_local_search"
                if initializer == "actor"
                else "baseline_initialized_local_search",
                "initializer": initializer,
                "local_search_passes": max_passes,
                "seed": seed,
                "eval_episode": eval_episode,
                **metrics,
                "avg_initializer_ms": float(np.mean(initializer_times)),
                "avg_refinement_ms": float(np.mean(refinement_times)),
                "avg_total_decision_ms": float(np.mean(total_times)),
                "avg_local_search_replacements": float(np.mean(replacement_counts)),
                "avg_local_search_change_rate": float(np.mean(change_rates)),
                "avg_local_search_passes_used": float(np.mean(passes_used)),
                "avg_initial_estimated_sum_rate_mbps": float(
                    np.mean([item["estimated_sum_rate_mbps"] for item in init_estimates])
                ),
                "avg_initial_estimated_interference_violation_rate": float(
                    np.mean(
                        [
                            item["estimated_interference_violation_rate"]
                            for item in init_estimates
                        ]
                    )
                ),
                "avg_final_estimated_sum_rate_mbps": float(
                    np.mean([item["estimated_sum_rate_mbps"] for item in final_estimates])
                ),
                "avg_final_estimated_interference_violation_rate": float(
                    np.mean(
                        [
                            item["estimated_interference_violation_rate"]
                            for item in final_estimates
                        ]
                    )
                ),
            }
        )
    return rows


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metric_columns = [
        column
        for column in frame.columns
        if column.startswith("avg_") and pd.api.types.is_numeric_dtype(frame[column])
    ]
    summary = frame.groupby(
        ["method", "category", "initializer", "local_search_passes"],
        as_index=False,
    ).agg({column: ["mean", "std"] for column in metric_columns})
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary.sort_values(
        ["avg_interference_violation_rate_mean", "avg_sum_rate_mbps_mean"],
        ascending=[True, False],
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
        "initializers": args.initializers,
        "local_search_passes": args.local_search_passes,
        "local_search_violation_weight": args.local_search_violation_weight,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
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
        trainer.model.eval()
        for initializer in args.initializers:
            for max_passes in args.local_search_passes:
                eval_rows.extend(
                    evaluate_initializer(
                        trainer,
                        initializer,
                        max_passes,
                        env_config,
                        args,
                        seed,
                        device,
                    )
                )
                flush_outputs(args.output_dir, eval_rows, train_rows)

    flush_outputs(args.output_dir, eval_rows, train_rows)
    print("Policy-initialized local search experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
