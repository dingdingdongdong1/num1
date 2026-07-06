from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch

from src.algorithms import (
    IndependentDQNTrainer,
    IndependentPPOTrainer,
    MAPPOGATTrainer,
)
from src.algorithms.independent_dqn import IndependentDQNConfig
from src.algorithms.independent_ppo import IndependentPPOConfig
from src.algorithms.mappo_gat import MAPPOGATConfig
from src.envs import SpectrumEnvConfig
from src.utils.metrics import write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RL agents for collaborative spectrum planning."
    )
    parser.add_argument(
        "--algorithm",
        choices=["independent_dqn", "independent_ppo", "mappo_gat"],
        required=True,
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--episode-length", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rl"))
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def make_trainer(
    algorithm: str,
    env_config: SpectrumEnvConfig,
    episodes: int,
    hidden_dim: int,
    seed: int,
    device: str,
):
    if algorithm == "independent_dqn":
        config = IndependentDQNConfig(episodes=episodes, hidden_dim=hidden_dim)
        return IndependentDQNTrainer(env_config, config, seed=seed, device=device), config
    if algorithm == "independent_ppo":
        config = IndependentPPOConfig(episodes=episodes, hidden_dim=hidden_dim)
        return IndependentPPOTrainer(env_config, config, seed=seed, device=device), config
    if algorithm == "mappo_gat":
        config = MAPPOGATConfig(episodes=episodes, hidden_dim=hidden_dim)
        return MAPPOGATTrainer(env_config, config, seed=seed, device=device), config
    raise ValueError(f"unknown algorithm: {algorithm}")


def plot_training(rows: List[Dict[str, float]], output_dir: Path, algorithm: str) -> None:
    episodes = [int(row["episode"]) for row in rows]
    reward = [float(row["reward"]) for row in rows]
    throughput = [float(row["avg_sum_rate_mbps"]) for row in rows]
    fairness = [float(row["avg_jain_fairness"]) for row in rows]
    interference = [float(row["avg_interference_violation_rate"]) for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].plot(episodes, reward, color="#2f6f9f")
    axes[0, 0].set_title("Episode reward")
    axes[0, 0].set_xlabel("Episode")

    axes[0, 1].plot(episodes, throughput, color="#4f8f5f")
    axes[0, 1].set_title("Average sum rate")
    axes[0, 1].set_ylabel("Mbps")
    axes[0, 1].set_xlabel("Episode")

    axes[1, 0].plot(episodes, fairness, color="#7353ba")
    axes[1, 0].set_title("Jain fairness")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_xlabel("Episode")

    axes[1, 1].plot(episodes, interference, color="#b85c38")
    axes[1, 1].set_title("Interference violation rate")
    axes[1, 1].set_ylim(0.0, 1.05)
    axes[1, 1].set_xlabel("Episode")

    fig.savefig(output_dir / f"{algorithm}_training.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    env_config = SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
    )
    trainer, algo_config = make_trainer(
        args.algorithm,
        env_config,
        episodes=args.episodes,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        device=device,
    )

    output_dir = args.output_dir / args.algorithm
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "algorithm": args.algorithm,
        "seed": args.seed,
        "device": device,
        "env_config": env_config.to_dict(),
        "algorithm_config": algo_config.to_dict(),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    rows = trainer.train()
    write_csv(output_dir / "training_metrics.csv", rows)
    plot_training(rows, output_dir, args.algorithm)

    last = rows[-1]
    print(f"Training complete: {args.algorithm}")
    print(f"Output directory: {output_dir.resolve()}")
    print(
        f"Last episode reward={float(last['reward']):.3f}, "
        f"sum_rate={float(last['avg_sum_rate_mbps']):.3f} Mbps, "
        f"fairness={float(last['avg_jain_fairness']):.3f}, "
        f"interference_violation={float(last['avg_interference_violation_rate']):.3f}"
    )


if __name__ == "__main__":
    main()
