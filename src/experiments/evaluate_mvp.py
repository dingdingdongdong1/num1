from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

from src.baselines.policies import make_policy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import average_step_metrics, summarize_by_policy, write_csv


def run_episode(
    policy_name: str,
    config: SpectrumEnvConfig,
    env_seed: int,
    policy_seed: int,
) -> Dict[str, float]:
    env = MultiCellSpectrumEnv(config=config, seed=env_seed)
    policy = make_policy(policy_name, seed=policy_seed)
    observation = env.reset(seed=env_seed)
    policy.reset()
    step_metrics: List[Dict[str, float]] = []

    while True:
        actions = policy.act(observation, env)
        observation, reward, terminated, truncated, info = env.step(actions)
        step_metrics.append(
            {
                "sum_rate_mbps": float(info["sum_rate_mbps"]),
                "served_mbits": float(info["served_mbits"]),
                "jain_fairness": float(info["jain_fairness"]),
                "qos_violation_rate": float(info["qos_violation_rate"]),
                "interference_violation_rate": float(
                    info["interference_violation_rate"]
                ),
                "switching_rate": float(info["switching_rate"]),
                "mean_sinr_db": float(info["mean_sinr_db"]),
                "reward": float(reward),
            }
        )
        if terminated or truncated:
            break

    return average_step_metrics(step_metrics)


def plot_summary(summary_rows: List[Dict[str, float]], output_dir: Path) -> None:
    policies = [str(row["policy"]) for row in summary_rows]
    throughput = [float(row["avg_sum_rate_mbps_mean"]) for row in summary_rows]
    fairness = [float(row["avg_jain_fairness_mean"]) for row in summary_rows]
    violations = [
        float(row["avg_interference_violation_rate_mean"]) for row in summary_rows
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    axes[0].bar(policies, throughput, color="#2f6f9f")
    axes[0].set_title("Sum rate")
    axes[0].set_ylabel("Mbps")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(policies, fairness, color="#4f8f5f")
    axes[1].set_title("Jain fairness")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].tick_params(axis="x", rotation=25)

    axes[2].bar(policies, violations, color="#b85c38")
    axes[2].set_title("Interference violations")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].tick_params(axis="x", rotation=25)

    fig.savefig(output_dir / "mvp_baseline_comparison.png", dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MVP baselines for multi-cell spectrum sharing."
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--episode-length", type=int, default=100)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["random", "static_reuse", "greedy_sinr"],
        help="Policies to evaluate.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mvp"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = SpectrumEnvConfig(
        num_cells=args.num_cells,
        users_per_cell=args.users_per_cell,
        num_channels=args.num_channels,
        episode_length=args.episode_length,
    )

    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2)

    episode_rows = []
    for episode_idx in range(args.episodes):
        env_seed = args.seed + episode_idx
        for policy_idx, policy_name in enumerate(args.policies):
            metrics = run_episode(
                policy_name=policy_name,
                config=config,
                env_seed=env_seed,
                policy_seed=args.seed + 10_000 * policy_idx + episode_idx,
            )
            row = {
                "policy": policy_name,
                "episode": episode_idx,
                "env_seed": env_seed,
                **metrics,
            }
            episode_rows.append(row)

    summary_rows = summarize_by_policy(episode_rows)
    write_csv(args.output_dir / "episode_metrics.csv", episode_rows)
    write_csv(args.output_dir / "summary.csv", summary_rows)
    plot_summary(summary_rows, args.output_dir)

    print("MVP baseline evaluation complete.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print("")
    print(
        f"{'policy':<16} {'sum_rate':>10} {'fairness':>10} "
        f"{'int_viol':>10} {'qos_viol':>10} {'reward':>10}"
    )
    for row in summary_rows:
        print(
            f"{str(row['policy']):<16} "
            f"{float(row['avg_sum_rate_mbps_mean']):>10.3f} "
            f"{float(row['avg_jain_fairness_mean']):>10.3f} "
            f"{float(row['avg_interference_violation_rate_mean']):>10.3f} "
            f"{float(row['avg_qos_violation_rate_mean']):>10.3f} "
            f"{float(row['avg_reward_mean']):>10.3f}"
        )


if __name__ == "__main__":
    main()
