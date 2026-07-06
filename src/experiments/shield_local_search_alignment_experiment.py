from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import (
    GreedySinrPolicy,
    initial_actions_for_strategy,
    refine_interference_local_search,
)
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.envs.spectrum_env import dbm_to_watt
from src.utils.metrics import average_step_metrics, write_csv


@dataclass(frozen=True)
class AlignmentMethod:
    name: str
    category: str
    initializer: str
    controller: str


METHODS = [
    AlignmentMethod("actor_init_shield", "shield", "actor", "shield"),
    AlignmentMethod("last_init_shield", "shield", "last", "shield"),
    AlignmentMethod("greedy_init_shield", "shield", "greedy_sinr", "shield"),
    AlignmentMethod(
        "last_init_standard_local_search",
        "standard_local_search",
        "last",
        "standard_local_search",
    ),
    AlignmentMethod(
        "actor_init_standard_local_search",
        "standard_local_search",
        "actor",
        "standard_local_search",
    ),
    AlignmentMethod(
        "last_init_aligned_local_search",
        "objective_aligned_local_search",
        "last",
        "aligned_local_search",
    ),
    AlignmentMethod(
        "actor_init_aligned_local_search",
        "objective_aligned_local_search",
        "actor",
        "aligned_local_search",
    ),
]

DISPLAY_NAMES = {
    "actor_init_shield": "Actor+Shield",
    "last_init_shield": "Last+Shield",
    "greedy_init_shield": "Greedy+Shield",
    "last_init_standard_local_search": "Last-init LS",
    "actor_init_standard_local_search": "Actor-init LS",
    "last_init_aligned_local_search": "Last-init aligned LS",
    "actor_init_aligned_local_search": "Actor-init aligned LS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare shield and local-search controllers under aligned initialization and objectives."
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
        choices=[method.name for method in METHODS],
        default=[method.name for method in METHODS],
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
    parser.add_argument("--local-search-passes", type=int, default=2)
    parser.add_argument("--local-search-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/shield_local_search_alignment_v1"),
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


def get_initializer_actions(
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


def weighted_local_search_tuple(
    env: MultiCellSpectrumEnv,
    actions: np.ndarray,
    threshold_watt: float,
    violation_weight: float,
    switching_weight: float,
    original_channel: int,
    candidate_channel: int,
) -> tuple[float, int, float, float, int]:
    estimate = env.estimate_rates_for_actions(actions)
    violation_rate = float(np.mean(estimate["interference_watt"] > threshold_watt))
    sum_rate_mbps = float(estimate["sum_rate_mbps"])
    switch_cost = 0.0 if candidate_channel == original_channel else 1.0
    score = sum_rate_mbps - violation_weight * violation_rate - switching_weight * switch_cost
    keep_original = int(candidate_channel == original_channel)
    return (
        score,
        keep_original,
        -violation_rate,
        sum_rate_mbps,
        -int(candidate_channel),
    )


def refine_objective_aligned_local_search(
    env: MultiCellSpectrumEnv,
    observation: Dict[str, object],
    initial_actions: np.ndarray,
    max_passes: int,
    violation_weight: float,
    switching_weight: float,
) -> tuple[np.ndarray, Dict[str, float]]:
    actions = np.asarray(initial_actions, dtype=int).copy()
    threshold = dbm_to_watt(env.config.interference_threshold_dbm)
    order = np.argsort(-np.asarray(observation["cell_loads_bits"], dtype=float))
    replacements = 0
    passes_used = 0
    for pass_idx in range(max_passes):
        changed = False
        passes_used = pass_idx + 1
        for cell_idx in order:
            original = int(actions[cell_idx])
            best_channel = original
            best_tuple = weighted_local_search_tuple(
                env,
                actions,
                threshold,
                violation_weight,
                switching_weight,
                original,
                original,
            )
            for channel in range(env.action_size):
                candidate = actions.copy()
                candidate[cell_idx] = channel
                candidate_tuple = weighted_local_search_tuple(
                    env,
                    candidate,
                    threshold,
                    violation_weight,
                    switching_weight,
                    original,
                    channel,
                )
                if candidate_tuple > best_tuple:
                    best_tuple = candidate_tuple
                    best_channel = channel
            if best_channel != original:
                actions[cell_idx] = best_channel
                changed = True
                replacements += 1
        if not changed:
            break
    return actions, {
        "replacements": float(replacements),
        "passes_used": float(passes_used),
        "change_rate": float(np.mean(actions != np.asarray(initial_actions, dtype=int))),
    }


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


def standard_local_search_reference(
    env: MultiCellSpectrumEnv,
    observation: Dict[str, object],
    args: argparse.Namespace,
) -> np.ndarray:
    initial = initial_actions_for_strategy(
        "last", observation, env, np.random.default_rng(0)
    )
    actions, _ = refine_interference_local_search(
        env,
        observation,
        initial,
        max_passes=args.local_search_passes,
        violation_weight=args.local_search_violation_weight,
    )
    return np.asarray(actions, dtype=int)


def choose_controller_actions(
    method: AlignmentMethod,
    initial_actions: np.ndarray,
    env: MultiCellSpectrumEnv,
    observation: Dict[str, object],
    shield_config: SafetyShieldConfig,
    args: argparse.Namespace,
) -> tuple[np.ndarray, Dict[str, float]]:
    if method.controller == "shield":
        actions = repair_actions(env, initial_actions, shield_config)
        return np.asarray(actions, dtype=int), {
            "replacements": float(np.sum(actions != initial_actions)),
            "passes_used": float(shield_config.max_passes),
            "change_rate": float(np.mean(actions != initial_actions)),
        }
    if method.controller == "standard_local_search":
        actions, diagnostics = refine_interference_local_search(
            env,
            observation,
            initial_actions,
            max_passes=args.local_search_passes,
            violation_weight=args.local_search_violation_weight,
        )
        return np.asarray(actions, dtype=int), {
            "replacements": float(diagnostics["local_search_replacements"]),
            "passes_used": float(diagnostics["local_search_passes_used"]),
            "change_rate": float(diagnostics["local_search_change_rate"]),
        }
    if method.controller == "aligned_local_search":
        return refine_objective_aligned_local_search(
            env,
            observation,
            initial_actions,
            max_passes=args.local_search_passes,
            violation_weight=args.shield_violation_weight,
            switching_weight=args.shield_switching_weight,
        )
    raise ValueError(f"Unknown controller: {method.controller}")


def evaluate_method(
    trainer: MAPPOGATTrainer,
    method: AlignmentMethod,
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
    device: str,
    shield_config: SafetyShieldConfig,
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
        controller_times = []
        total_times = []
        replacements = []
        change_rates = []
        passes_used = []
        agreement_with_standard_ls = []

        while True:
            initial, init_ms = get_initializer_actions(
                method.initializer,
                trainer,
                observation,
                env,
                rng,
                device,
            )
            initial_estimate = estimated_action_metrics(env, initial)
            standard_ref = standard_local_search_reference(env, observation, args)
            (actions, diagnostics), controller_ms = timed_call(
                "cpu",
                lambda: choose_controller_actions(
                    method,
                    initial,
                    env,
                    observation,
                    shield_config,
                    args,
                ),
            )
            final_estimate = estimated_action_metrics(env, actions)
            observation, _, terminated, truncated, info = env.step(actions)

            step_metrics.append(info)
            init_estimates.append(initial_estimate)
            final_estimates.append(final_estimate)
            initializer_times.append(init_ms)
            controller_times.append(controller_ms)
            total_times.append(init_ms + controller_ms)
            replacements.append(float(diagnostics["replacements"]))
            change_rates.append(float(diagnostics["change_rate"]))
            passes_used.append(float(diagnostics["passes_used"]))
            agreement_with_standard_ls.append(float(np.mean(actions == standard_ref)))
            if terminated or truncated:
                break

        metrics = average_step_metrics(step_metrics)
        rows.append(
            {
                "method": method.name,
                "display_name": DISPLAY_NAMES[method.name],
                "category": method.category,
                "initializer": method.initializer,
                "controller": method.controller,
                "seed": seed,
                "eval_episode": eval_episode,
                **metrics,
                "avg_initializer_ms": float(np.mean(initializer_times)),
                "avg_controller_ms": float(np.mean(controller_times)),
                "avg_total_decision_ms": float(np.mean(total_times)),
                "avg_replacements": float(np.mean(replacements)),
                "avg_change_rate": float(np.mean(change_rates)),
                "avg_passes_used": float(np.mean(passes_used)),
                "avg_standard_ls_agreement": float(np.mean(agreement_with_standard_ls)),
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
        ["method", "display_name", "category", "initializer", "controller"],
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


def compact_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = [
        "actor_init_shield",
        "last_init_shield",
        "greedy_init_shield",
        "last_init_standard_local_search",
        "actor_init_standard_local_search",
        "last_init_aligned_local_search",
        "actor_init_aligned_local_search",
    ]
    for method_name in order:
        selected = summary[summary["method"] == method_name]
        if selected.empty:
            continue
        item = selected.iloc[0]
        rows.append(
            {
                "method": item["display_name"],
                "rate": float(item["avg_sum_rate_mbps_mean"]),
                "interf": float(item["avg_interference_violation_rate_mean"]),
                "dep": float(item["avg_change_rate_mean"]),
                "agree_ls": float(item["avg_standard_ls_agreement_mean"]),
                "time_ms": float(item["avg_total_decision_ms_mean"]),
            }
        )
    return pd.DataFrame(rows)


def write_compact_latex(table: pd.DataFrame, path: Path) -> None:
    if table.empty:
        return
    table.to_latex(path, index=False, escape=True, float_format="%.3f")


def flush_outputs(
    output_dir: Path,
    eval_rows: List[Dict[str, object]],
    train_rows: List[Dict[str, object]],
) -> None:
    if not eval_rows:
        return
    write_csv(output_dir / "evaluation_metrics.csv", eval_rows)
    summary = summarize(eval_rows)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8")
    table = compact_table(summary)
    table.to_csv(output_dir / "alignment_table.csv", index=False, encoding="utf-8")
    write_compact_latex(table, output_dir / "alignment_table.tex")
    if train_rows:
        write_csv(output_dir / "training_metrics.csv", train_rows)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_methods = [method for method in METHODS if method.name in set(args.methods)]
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
        "seeds": args.seeds,
        "methods": [method.name for method in selected_methods],
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "bc_regularization_coef": args.bc_regularization_coef,
        "local_search_passes": args.local_search_passes,
        "local_search_violation_weight": args.local_search_violation_weight,
        "shield_config": {
            "max_passes": shield_config.max_passes,
            "violation_weight": shield_config.violation_weight,
            "rate_weight": shield_config.rate_weight,
            "switching_weight": shield_config.switching_weight,
        },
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
        for method in selected_methods:
            eval_rows.extend(
                evaluate_method(
                    trainer,
                    method,
                    env_config,
                    args,
                    seed,
                    device,
                    shield_config,
                )
            )
            flush_outputs(args.output_dir, eval_rows, train_rows)

    flush_outputs(args.output_dir, eval_rows, train_rows)
    print("Shield/local-search alignment experiment complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
