from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.algorithms.features import build_node_features
from src.algorithms.mappo_gat import MAPPOGATConfig, MAPPOGATTrainer
from src.algorithms.safety_shield import SafetyShieldConfig
from src.baselines.policies import GreedySinrPolicy, InterferenceLocalSearchPolicy
from src.envs import MultiCellSpectrumEnv, SpectrumEnvConfig
from src.utils.metrics import write_csv


TEACHERS = ["greedy_sinr", "interference_local_search", "mixed"]
DISPLAY_NAMES = {
    "greedy_sinr": "Greedy SINR",
    "interference_local_search": "Interference local search",
    "mixed": "Mixed",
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
        description="Teacher sanity diagnostics for MAPPO-GAT BC warm starts."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
    )
    parser.add_argument("--sample-episodes", type=int, default=20)
    parser.add_argument("--bc-pretrain-episodes", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=80)
    parser.add_argument("--num-cells", type=int, default=7)
    parser.add_argument("--users-per-cell", type=int, default=5)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--mixed-teacher-ratio", type=float, default=0.5)
    parser.add_argument("--teacher-max-passes", type=int, default=2)
    parser.add_argument("--teacher-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-max-passes", type=int, default=2)
    parser.add_argument("--shield-violation-weight", type=float, default=100.0)
    parser.add_argument("--shield-switching-weight", type=float, default=0.05)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/teacher_diagnostics_v1")
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def make_policies(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "greedy_sinr": GreedySinrPolicy(),
        "interference_local_search": InterferenceLocalSearchPolicy(
            max_passes=args.teacher_max_passes,
            violation_weight=args.teacher_violation_weight,
        ),
    }


def teacher_actions(
    teacher: str,
    policies: Dict[str, object],
    observation: Dict[str, object],
    env: MultiCellSpectrumEnv,
    rng: np.random.Generator,
    mixed_teacher_ratio: float,
) -> np.ndarray:
    if teacher == "greedy_sinr":
        return policies["greedy_sinr"].act(observation, env)
    if teacher == "interference_local_search":
        return policies["interference_local_search"].act(observation, env)
    if teacher == "mixed":
        selected = (
            "interference_local_search"
            if rng.random() < min(max(mixed_teacher_ratio, 0.0), 1.0)
            else "greedy_sinr"
        )
        return policies[selected].act(observation, env)
    raise ValueError(f"unknown teacher: {teacher}")


def model_actions(
    trainer: MAPPOGATTrainer,
    observation: Dict[str, object],
    env: MultiCellSpectrumEnv,
) -> tuple[np.ndarray, float]:
    features = build_node_features(observation, env.action_size, env.num_agents)
    adjacency = np.asarray(observation["interference_graph"], dtype=np.float32)
    x = torch.as_tensor(features, dtype=torch.float32, device=trainer.device)
    adj = torch.as_tensor(adjacency, dtype=torch.float32, device=trainer.device)
    with torch.no_grad():
        logits, _ = trainer.model(x, adj)
        actions = logits.argmax(dim=-1).cpu().numpy().astype(int)
    return actions, 0.0


def teacher_disagreement_rows(
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
) -> Dict[str, object]:
    policies = make_policies(args)
    for policy in policies.values():
        policy.reset()
    rng = np.random.default_rng(seed + 700_000)
    total = 0
    greedy_local = 0
    mixed_greedy = 0
    mixed_local = 0

    for episode in range(args.sample_episodes):
        env_seed = seed + 30_000 + episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        while True:
            greedy = teacher_actions(
                "greedy_sinr",
                policies,
                observation,
                env,
                rng,
                args.mixed_teacher_ratio,
            )
            local = teacher_actions(
                "interference_local_search",
                policies,
                observation,
                env,
                rng,
                args.mixed_teacher_ratio,
            )
            mixed = teacher_actions(
                "mixed",
                policies,
                observation,
                env,
                rng,
                args.mixed_teacher_ratio,
            )
            total += env.num_agents
            greedy_local += int(np.sum(greedy != local))
            mixed_greedy += int(np.sum(mixed != greedy))
            mixed_local += int(np.sum(mixed != local))
            observation, _, terminated, truncated, _ = env.step(greedy)
            if terminated or truncated:
                break

    return {
        "seed": seed,
        "state_rollout_policy": "greedy_sinr",
        "sample_episodes": args.sample_episodes,
        "cell_decisions": total,
        "greedy_local_disagreement": greedy_local / total,
        "mixed_greedy_disagreement": mixed_greedy / total,
        "mixed_local_disagreement": mixed_local / total,
    }


def make_trainer(
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
    device: str,
    teacher: str,
) -> MAPPOGATTrainer:
    config = MAPPOGATConfig(
        episodes=0,
        hidden_dim=args.hidden_dim,
        bc_pretrain_episodes=0,
        learning_rate=1e-4,
        bc_regularization_coef=1.0,
        bc_teacher=teacher,
        mixed_teacher_ratio=args.mixed_teacher_ratio,
        teacher_max_passes=args.teacher_max_passes,
        teacher_violation_weight=args.teacher_violation_weight,
    )
    return MAPPOGATTrainer(env_config, config, seed=seed, device=device)


def imitation_accuracy(
    trainer: MAPPOGATTrainer,
    eval_teacher: str,
    env_config: SpectrumEnvConfig,
    args: argparse.Namespace,
    seed: int,
) -> Dict[str, object]:
    policies = make_policies(args)
    for policy in policies.values():
        policy.reset()
    rng = np.random.default_rng(seed + 800_000)
    total = 0
    correct = 0
    losses: List[float] = []

    trainer.model.eval()
    for episode in range(args.sample_episodes):
        env_seed = seed + 40_000 + episode
        env = MultiCellSpectrumEnv(env_config, seed=env_seed)
        observation = env.reset(seed=env_seed)
        while True:
            target_actions = teacher_actions(
                eval_teacher,
                policies,
                observation,
                env,
                rng,
                args.mixed_teacher_ratio,
            ).astype(np.int64)
            features = build_node_features(observation, env.action_size, env.num_agents)
            adjacency = np.asarray(observation["interference_graph"], dtype=np.float32)
            x = torch.as_tensor(features, dtype=torch.float32, device=trainer.device)
            adj = torch.as_tensor(adjacency, dtype=torch.float32, device=trainer.device)
            target = torch.as_tensor(
                target_actions, dtype=torch.long, device=trainer.device
            )
            with torch.no_grad():
                logits, _ = trainer.model(x, adj)
                predicted = logits.argmax(dim=-1).cpu().numpy().astype(int)
                loss = F.cross_entropy(logits, target)
            total += env.num_agents
            correct += int(np.sum(predicted == target_actions))
            losses.append(float(loss.detach().cpu()))
            observation, _, terminated, truncated, _ = env.step(target_actions)
            if terminated or truncated:
                break
    trainer.model.train()
    return {
        "evaluated_teacher": eval_teacher,
        "evaluated_teacher_display": DISPLAY_NAMES[eval_teacher],
        "cell_decisions": total,
        "action_accuracy": correct / total,
        "cross_entropy": float(np.mean(losses)) if losses else 0.0,
    }


def summarize_diagnostics(
    disagreement_rows: List[Dict[str, object]],
    imitation_rows: List[Dict[str, object]],
    prefinetune_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    summary_rows: List[Dict[str, object]] = []
    disagreement = pd.DataFrame(disagreement_rows)
    for metric in [
        "greedy_local_disagreement",
        "mixed_greedy_disagreement",
        "mixed_local_disagreement",
    ]:
        values = disagreement[metric].astype(float)
        summary_rows.append(
            {
                "diagnostic": "teacher_action_disagreement",
                "group": metric,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "n": int(len(values)),
            }
        )

    imitation = pd.DataFrame(imitation_rows)
    for keys, group in imitation.groupby(["trained_teacher", "evaluated_teacher"]):
        trained_teacher, evaluated_teacher = keys
        values = group["action_accuracy"].astype(float)
        summary_rows.append(
            {
                "diagnostic": "bc_imitation_accuracy",
                "group": f"{trained_teacher}->{evaluated_teacher}",
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "n": int(len(values)),
            }
        )

    prefinetune = pd.DataFrame(prefinetune_rows)
    if not prefinetune.empty:
        seed_level = prefinetune.groupby(
            ["method", "trained_teacher", "shielded", "seed"], as_index=False
        )[[metric for metric in METRICS if metric in prefinetune.columns]].mean()
        for keys, group in seed_level.groupby(["method", "trained_teacher", "shielded"]):
            method, trained_teacher, shielded = keys
            for metric in [metric for metric in METRICS if metric in group.columns]:
                values = group[metric].astype(float)
                summary_rows.append(
                    {
                        "diagnostic": "bc_prefinetune_eval",
                        "group": f"{method}:{trained_teacher}:shielded={shielded}:{metric}",
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                        "n": int(len(values)),
                    }
                )

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "teacher_diagnostics_summary.csv", index=False, encoding="utf-8"
    )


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
        "seeds": args.seeds,
        "sample_episodes": args.sample_episodes,
        "bc_pretrain_episodes": args.bc_pretrain_episodes,
        "eval_episodes": args.eval_episodes,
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

    disagreement_rows: List[Dict[str, object]] = []
    imitation_rows: List[Dict[str, object]] = []
    prefinetune_rows: List[Dict[str, object]] = []

    for seed in args.seeds:
        disagreement_rows.append(teacher_disagreement_rows(env_config, args, seed))
        write_csv(args.output_dir / "teacher_action_disagreement.csv", disagreement_rows)

        for teacher in TEACHERS:
            trainer = make_trainer(env_config, args, seed, device, teacher)
            bc_loss = trainer.behavior_clone_from_teacher(
                episodes=args.bc_pretrain_episodes,
                seed=seed + 50_000,
                teacher=teacher,
            )

            for eval_teacher in TEACHERS:
                row = imitation_accuracy(
                    trainer,
                    eval_teacher,
                    env_config,
                    args,
                    seed,
                )
                row.update(
                    {
                        "trained_teacher": teacher,
                        "trained_teacher_display": DISPLAY_NAMES[teacher],
                        "seed": seed,
                        "bc_loss": bc_loss,
                    }
                )
                imitation_rows.append(row)

            for shielded in [False, True]:
                evaluated = trainer.evaluate(
                    episodes=args.eval_episodes,
                    seed=seed + 60_000,
                    use_safety_shield=shielded,
                    shield_config=shield_config,
                )
                for row in evaluated:
                    row["method"] = f"bc_only_{teacher}{'_shielded' if shielded else ''}"
                    row["category"] = "bc_prefinetune_shielded" if shielded else "bc_prefinetune"
                    row["trained_teacher"] = teacher
                    row["trained_teacher_display"] = DISPLAY_NAMES[teacher]
                    row["seed"] = seed
                    row["shielded"] = shielded
                    row["bc_loss"] = bc_loss
                prefinetune_rows.extend(evaluated)

            write_csv(args.output_dir / "bc_imitation_accuracy.csv", imitation_rows)
            write_csv(args.output_dir / "bc_prefinetune_eval.csv", prefinetune_rows)
            summarize_diagnostics(
                disagreement_rows,
                imitation_rows,
                prefinetune_rows,
                args.output_dir,
            )

    summarize_diagnostics(
        disagreement_rows,
        imitation_rows,
        prefinetune_rows,
        args.output_dir,
    )
    print("Teacher diagnostics complete.")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
