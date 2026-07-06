from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig, repair_actions
from src.baselines.policies import GreedySinrPolicy, InterferenceLocalSearchPolicy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure lightweight per-slot decision time for learned and search controllers."
    )
    parser.add_argument("--num-cells", nargs="+", type=int, default=[5, 7, 9, 11, 13, 15])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=80)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/runtime_scaling_v1"))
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
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return output, elapsed_ms


def actor_action(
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


def measure_seed(
    num_cells: int,
    seed: int,
    args: argparse.Namespace,
    device: str,
) -> List[Dict[str, object]]:
    env_config = SpectrumEnvConfig(
        num_cells=num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.warmup_steps + args.measure_steps,
    )
    trainer = MAPPOGATTrainer(
        env_config,
        MAPPOGATConfig(episodes=0, hidden_dim=args.hidden_dim),
        seed=seed,
        device=device,
    )
    trainer.model.eval()
    shield_config = SafetyShieldConfig()
    local_search = InterferenceLocalSearchPolicy()
    greedy = GreedySinrPolicy()
    env = MultiCellSpectrumEnv(env_config, seed=seed + 90_000 + num_cells)
    observation = env.reset(seed=seed + 90_000 + num_cells)
    rows: List[Dict[str, object]] = []

    for step in range(args.warmup_steps + args.measure_steps):
        actor_actions, actor_ms = timed_call(
            device, lambda: actor_action(trainer, observation, env)
        )
        repaired_actions, shield_ms = timed_call(
            device, lambda: repair_actions(env, actor_actions, shield_config)
        )
        _, local_search_ms = timed_call(
            device, lambda: local_search.act(observation, env)
        )
        _, greedy_ms = timed_call(device, lambda: greedy.act(observation, env))

        if step >= args.warmup_steps:
            rows.append(
                {
                    "num_cells": num_cells,
                    "seed": seed,
                    "step": step - args.warmup_steps,
                    "device": device,
                    "actor_forward_ms": actor_ms,
                    "shield_repair_ms": shield_ms,
                    "actor_plus_shield_ms": actor_ms + shield_ms,
                    "local_search_ms": local_search_ms,
                    "greedy_sinr_ms": greedy_ms,
                }
            )

        observation, _, terminated, truncated, _ = env.step(repaired_actions)
        if terminated or truncated:
            break
    return rows


def summarize(rows: List[Dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame()
    metrics = [
        "actor_forward_ms",
        "shield_repair_ms",
        "actor_plus_shield_ms",
        "local_search_ms",
        "greedy_sinr_ms",
    ]
    summary = frame.groupby(["num_cells", "device"])[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(column).strip("_") for column in summary.columns]
    return summary.reset_index()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "num_cells": args.num_cells,
        "seeds": args.seeds,
        "episode_length": args.episode_length,
        "warmup_steps": args.warmup_steps,
        "measure_steps": args.measure_steps,
        "num_channels": args.num_channels,
        "users_per_cell": args.users_per_cell,
        "hidden_dim": args.hidden_dim,
        "device": device,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    rows: List[Dict[str, object]] = []
    for num_cells in args.num_cells:
        for seed in args.seeds:
            rows.extend(measure_seed(num_cells, seed, args, device))
            pd.DataFrame(rows).to_csv(
                args.output_dir / "runtime_metrics.csv",
                index=False,
                encoding="utf-8",
            )
            summarize(rows).to_csv(
                args.output_dir / "summary.csv",
                index=False,
                encoding="utf-8",
            )
    print("Runtime scaling diagnostic complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
