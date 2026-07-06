from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import pandas as pd


DISPLAY_NAMES: Dict[str, str] = {
    "random": "Random",
    "random_shielded": "Random+Shield",
    "static_reuse": "Static reuse",
    "static_reuse_shielded": "Static+Shield",
    "greedy_sinr": "Greedy SINR",
    "greedy_sinr_shielded": "Greedy+Shield",
    "dsatur_coloring": "DSATUR coloring",
    "dsatur_coloring_shielded": "DSATUR+Shield",
    "interference_local_search": "Interference local search",
    "interference_local_search_shielded": "Local search+Shield",
    "independent_dqn": "Independent DQN",
    "independent_dqn_shielded": "DQN+Shield",
    "independent_ppo": "Independent PPO",
    "independent_ppo_shielded": "PPO+Shield",
    "mappo_gat": "MAPPO-GAT",
    "mappo_gat_shielded": "MAPPO-GAT+Shield",
    "mappo_gat_bc": "MAPPO-GAT-BC",
    "mappo_gat_bc_shielded": "MAPPO-GAT-BC+Shield",
    "mappo_gat_bc_repair_bc": "MAPPO-GAT-BC+Repair-BC",
    "mappo_gat_bc_repair_bc_shielded": "MAPPO-GAT-BC+Repair-BC+Shield",
    "mappo_gat_bc_greedy": "MAPPO-GAT-BC(Greedy)",
    "mappo_gat_bc_greedy_shielded": "MAPPO-GAT-BC(Greedy)+Shield",
    "mappo_gat_bc_local": "MAPPO-GAT-BC(Local)",
    "mappo_gat_bc_local_shielded": "MAPPO-GAT-BC(Local)+Shield",
    "mappo_gat_bc_mixed": "MAPPO-GAT-BC(Mixed)",
    "mappo_gat_bc_mixed_shielded": "MAPPO-GAT-BC(Mixed)+Shield",
    "mappo_gat_bc_shield_full": "MAPPO-GAT-BC+Full Shield",
    "mappo_gat_bc_shield_early": "MAPPO-GAT-BC+Early Stop",
}

CORE_METRICS = [
    "avg_sum_rate_mbps",
    "avg_interference_violation_rate",
    "avg_qos_violation_rate",
    "avg_shield_correction_rate",
    "avg_queue_backlog_mbits",
]

PAIRED_COMPARISONS = [
    ("mappo_gat_bc_shielded", "interference_local_search"),
    ("mappo_gat_bc_shielded", "greedy_sinr"),
    ("mappo_gat_bc_shielded", "random_shielded"),
    ("mappo_gat_bc_shielded", "mappo_gat_bc"),
    ("mappo_gat_bc", "mappo_gat"),
    ("mappo_gat_bc_shielded", "mappo_gat_shielded"),
]

TEACHER_PAIRED_COMPARISONS = [
    ("mappo_gat_bc_greedy_shielded", "interference_local_search"),
    ("mappo_gat_bc_local_shielded", "interference_local_search"),
    ("mappo_gat_bc_mixed_shielded", "interference_local_search"),
    ("mappo_gat_bc_local_shielded", "mappo_gat_bc_greedy_shielded"),
    ("mappo_gat_bc_mixed_shielded", "mappo_gat_bc_greedy_shielded"),
    ("mappo_gat_bc_local_shielded", "greedy_sinr"),
    ("mappo_gat_bc_mixed_shielded", "greedy_sinr"),
    ("mappo_gat_bc_local_shielded", "random_shielded"),
    ("mappo_gat_bc_mixed_shielded", "random_shielded"),
]

RAW_SHIELDED_PAIRS = [
    ("random", "random_shielded"),
    ("static_reuse", "static_reuse_shielded"),
    ("greedy_sinr", "greedy_sinr_shielded"),
    ("dsatur_coloring", "dsatur_coloring_shielded"),
    ("interference_local_search", "interference_local_search_shielded"),
    ("independent_dqn", "independent_dqn_shielded"),
    ("independent_ppo", "independent_ppo_shielded"),
    ("mappo_gat", "mappo_gat_shielded"),
    ("mappo_gat_bc", "mappo_gat_bc_shielded"),
    ("mappo_gat_bc_greedy", "mappo_gat_bc_greedy_shielded"),
    ("mappo_gat_bc_local", "mappo_gat_bc_local_shielded"),
    ("mappo_gat_bc_mixed", "mappo_gat_bc_mixed_shielded"),
]

T_CRITICAL_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build major-revision statistical tables and diagnostic figures."
    )
    parser.add_argument(
        "--main-dir",
        type=Path,
        default=Path("outputs/major_revision_v2"),
        help="Directory containing main evaluation_metrics.csv.",
    )
    parser.add_argument(
        "--generalization-dir",
        type=Path,
        default=Path("outputs/generalization_cells_full_v1"),
    )
    parser.add_argument(
        "--load-dir",
        type=Path,
        default=Path("outputs/load_sensitivity_full_v1"),
    )
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=Path("outputs/teacher_ablation_v1"),
    )
    parser.add_argument(
        "--shield-sensitivity-dir",
        type=Path,
        default=Path("outputs/shield_sensitivity_v1"),
    )
    parser.add_argument(
        "--teacher-diagnostics-dir",
        type=Path,
        default=Path("outputs/teacher_diagnostics_v1"),
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("outputs/runtime_scaling_v1"),
    )
    parser.add_argument(
        "--policy-init-local-search-dir",
        type=Path,
        default=Path("outputs/policy_initialized_local_search_v1"),
    )
    parser.add_argument(
        "--shield-local-search-alignment-dir",
        type=Path,
        default=Path("outputs/shield_local_search_alignment_v1"),
    )
    parser.add_argument(
        "--constraint-aware-dir",
        type=Path,
        default=Path("outputs/constraint_aware_v1"),
    )
    parser.add_argument(
        "--shield-bottleneck-dir",
        type=Path,
        default=Path("outputs/shield_bottleneck_v1"),
    )
    parser.add_argument(
        "--early-stop-load-dir",
        type=Path,
        default=Path("outputs/early_stop_load_validation_v1"),
    )
    parser.add_argument(
        "--repair-attribution-dir",
        type=Path,
        default=Path("outputs/repair_attribution_v1"),
    )
    parser.add_argument(
        "--reward-weight-dir",
        type=Path,
        default=Path("outputs/reward_weight_sensitivity_v1"),
    )
    parser.add_argument(
        "--bc-regularization-dir",
        type=Path,
        default=Path("outputs/bc_regularization_sensitivity_v1"),
    )
    parser.add_argument(
        "--repair-aware-imitation-dir",
        type=Path,
        default=Path("outputs/repair_aware_imitation_v1"),
    )
    parser.add_argument(
        "--observation-stress-dir",
        type=Path,
        default=Path("outputs/observation_stress_v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/revision_artifacts"),
    )
    return parser.parse_args()


def display_name(method: str) -> str:
    return DISPLAY_NAMES.get(method, method.replace("_", " "))


def available_metrics(frame: pd.DataFrame) -> List[str]:
    return [metric for metric in CORE_METRICS if metric in frame.columns]


def seed_level(frame: pd.DataFrame, group_keys: Iterable[str] = ()) -> pd.DataFrame:
    frame = frame.copy()
    frame["seed_key"] = frame["seed"].astype(int) % 10_000
    group = [*group_keys, "method", "category", "seed_key"]
    metrics = available_metrics(frame)
    output = frame.groupby(group, as_index=False)[metrics].mean()
    return output.rename(columns={"seed_key": "seed"})


def summarize_with_ci(seed_frame: pd.DataFrame) -> pd.DataFrame:
    metrics = available_metrics(seed_frame)
    rows = []
    for keys, group in seed_frame.groupby(["method", "category"], sort=False):
        method, category = keys
        output = {
            "method": method,
            "display_name": display_name(method),
            "category": category,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            values = group[metric].dropna().astype(float)
            n = len(values)
            mean_value = float(values.mean()) if n else float("nan")
            std_value = float(values.std(ddof=1)) if n > 1 else 0.0
            tcrit = T_CRITICAL_975.get(max(n - 1, 1), 1.96)
            half_width = tcrit * std_value / math.sqrt(n) if n > 1 else 0.0
            output[f"{metric}_mean"] = mean_value
            output[f"{metric}_std"] = std_value
            output[f"{metric}_ci95_low"] = mean_value - half_width
            output[f"{metric}_ci95_high"] = mean_value + half_width
        rows.append(output)
    return pd.DataFrame(rows).sort_values("avg_sum_rate_mbps_mean", ascending=False)


def rank_abs_diffs(values: List[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for idx in range(start, end):
            ranks[indexed[idx][0]] = average_rank
        start = end
    return ranks


def wilcoxon_signed_rank(left: List[float], right: List[float]) -> Dict[str, float]:
    diffs = [float(a) - float(b) for a, b in zip(left, right) if float(a) != float(b)]
    if not diffs:
        return {
            "n_pairs": len(left),
            "w_plus": 0.0,
            "w_stat": 0.0,
            "p_value": 1.0,
            "rank_biserial": 0.0,
        }
    ranks = rank_abs_diffs([abs(value) for value in diffs])
    w_plus = sum(rank for diff, rank in zip(diffs, ranks) if diff > 0)
    total_rank = sum(ranks)
    w_stat = min(w_plus, total_rank - w_plus)
    n = len(ranks)
    if n <= 20:
        scaled = [int(round(rank * 2)) for rank in ranks]
        observed = int(round(w_stat * 2))
        total = sum(scaled)
        counts = {0: 1}
        for rank in scaled:
            next_counts = counts.copy()
            for current, count in counts.items():
                next_counts[current + rank] = next_counts.get(current + rank, 0) + count
            counts = next_counts
        extreme = sum(
            count for rank_sum, count in counts.items() if min(rank_sum, total - rank_sum) <= observed
        )
        p_value = extreme / (2**n)
    else:
        mean = total_rank / 2.0
        variance = sum(rank * rank for rank in ranks) / 4.0
        z = max(0.0, abs(w_plus - mean) - 0.5) / math.sqrt(max(variance, 1e-12))
        p_value = math.erfc(z / math.sqrt(2.0))
    return {
        "n_pairs": n,
        "w_plus": float(w_plus),
        "w_stat": float(w_stat),
        "p_value": float(p_value),
        "rank_biserial": float((2.0 * w_plus - total_rank) / total_rank)
        if total_rank
        else 0.0,
    }


def add_adjusted_p_values(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "p_value" not in frame.columns:
        return frame
    output = frame.copy()
    p_values = output["p_value"].astype(float)
    m = len(p_values)
    order = p_values.sort_values().index.tolist()
    holm = pd.Series(1.0, index=output.index, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, (m - rank) * float(p_values.loc[idx]))
        running = max(running, adjusted)
        holm.loc[idx] = running
    bh = pd.Series(1.0, index=output.index, dtype=float)
    running_bh = 1.0
    for rank_from_end, idx in enumerate(reversed(order), start=1):
        rank = m - rank_from_end + 1
        adjusted = min(1.0, float(p_values.loc[idx]) * m / rank)
        running_bh = min(running_bh, adjusted)
        bh.loc[idx] = running_bh
    output["p_holm"] = holm
    output["p_bh_fdr"] = bh
    return output


def paired_tests(
    seed_frame: pd.DataFrame,
    comparisons: List[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    rows = []
    metrics = [metric for metric in ["avg_sum_rate_mbps", "avg_interference_violation_rate"] if metric in seed_frame.columns]
    for left, right in comparisons or PAIRED_COMPARISONS:
        left_frame = seed_frame[seed_frame["method"] == left]
        right_frame = seed_frame[seed_frame["method"] == right]
        if left_frame.empty or right_frame.empty:
            continue
        paired = left_frame.merge(right_frame, on="seed", suffixes=("_left", "_right"))
        if paired.empty:
            continue
        for metric in metrics:
            diff = paired[f"{metric}_left"] - paired[f"{metric}_right"]
            stats = wilcoxon_signed_rank(
                paired[f"{metric}_left"].tolist(),
                paired[f"{metric}_right"].tolist(),
            )
            rows.append(
                {
                    "comparison": f"{display_name(left)} vs {display_name(right)}",
                    "metric": metric,
                    "left_mean": float(paired[f"{metric}_left"].mean()),
                    "right_mean": float(paired[f"{metric}_right"].mean()),
                    "mean_delta": float(diff.mean()),
                    "std_delta": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                    "standardized_delta": float(diff.mean() / diff.std(ddof=1))
                    if len(diff) > 1 and float(diff.std(ddof=1)) != 0.0
                    else 0.0,
                    **stats,
                }
            )
    return add_adjusted_p_values(pd.DataFrame(rows))


def raw_shielded_table(seed_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for raw, shielded in RAW_SHIELDED_PAIRS:
        raw_frame = seed_frame[seed_frame["method"] == raw]
        shield_frame = seed_frame[seed_frame["method"] == shielded]
        if raw_frame.empty or shield_frame.empty:
            continue
        paired = raw_frame.merge(shield_frame, on="seed", suffixes=("_raw", "_shielded"))
        if paired.empty:
            continue
        output = {
            "method_family": display_name(raw),
            "raw_method": raw,
            "shielded_method": shielded,
        }
        for metric in available_metrics(seed_frame):
            output[f"raw_{metric}"] = float(paired[f"{metric}_raw"].mean())
            output[f"shielded_{metric}"] = float(paired[f"{metric}_shielded"].mean())
            output[f"delta_{metric}"] = float(
                (paired[f"{metric}_shielded"] - paired[f"{metric}_raw"]).mean()
            )
        rows.append(output)
    return pd.DataFrame(rows)


def write_latex_table(frame: pd.DataFrame, path: Path, columns: List[str]) -> None:
    available = [column for column in columns if column in frame.columns]
    frame[available].to_latex(path, index=False, escape=True, float_format="%.3f")


def plot_raw_shielded(raw_table: pd.DataFrame, output_dir: Path) -> None:
    if raw_table.empty or "delta_avg_sum_rate_mbps" not in raw_table.columns:
        return
    names = raw_table["method_family"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].bar(names, raw_table["delta_avg_sum_rate_mbps"], color="#4f8f5f")
    axes[0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].set_title("Shield gain in sum rate")
    axes[0].set_ylabel("Mbps")
    axes[0].tick_params(axis="x", rotation=30)
    if "delta_avg_interference_violation_rate" in raw_table.columns:
        axes[1].bar(names, raw_table["delta_avg_interference_violation_rate"], color="#b85c5c")
        axes[1].axhline(0.0, color="#333333", linewidth=0.8)
        axes[1].set_title("Shield change in interference violation")
        axes[1].set_ylabel("Rate")
        axes[1].tick_params(axis="x", rotation=30)
    fig.savefig(output_dir / "raw_vs_shielded_decomposition.png", dpi=300)
    plt.close(fig)


def plot_shield_correction(summary: pd.DataFrame, output_dir: Path) -> None:
    column = "avg_shield_correction_rate_mean"
    if column not in summary.columns:
        return
    frame = summary[summary[column] > 0].copy()
    if frame.empty:
        return
    frame = frame.sort_values(column, ascending=False)
    fig, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    axis.bar(frame["display_name"], frame[column], color="#2f6f9f")
    axis.set_ylabel("Fraction of corrected actions")
    axis.set_title("Safety-shield dependency")
    axis.set_ylim(0.0, max(1.0, float(frame[column].max()) * 1.1))
    axis.tick_params(axis="x", rotation=30)
    fig.savefig(output_dir / "shield_correction_comparison.png", dpi=300)
    plt.close(fig)


def plot_teacher_ablation(summary: pd.DataFrame, output_dir: Path) -> None:
    if summary.empty or "avg_sum_rate_mbps_mean" not in summary.columns:
        return
    frame = summary.copy().sort_values("avg_sum_rate_mbps_mean", ascending=False)
    names = frame["display_name"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axes[0].bar(names, frame["avg_sum_rate_mbps_mean"], color="#4f8f5f")
    axes[0].set_title("Teacher ablation: sum rate")
    axes[0].set_ylabel("Mbps")
    axes[0].tick_params(axis="x", rotation=30)
    if "avg_interference_violation_rate_mean" in frame.columns:
        axes[1].bar(names, frame["avg_interference_violation_rate_mean"], color="#b85c5c")
        axes[1].set_title("Teacher ablation: interference violation")
        axes[1].set_ylabel("Rate")
        axes[1].tick_params(axis="x", rotation=30)
    fig.savefig(output_dir / "teacher_ablation_summary.png", dpi=300)
    plt.close(fig)


def analyze_teacher_ablation(teacher_dir: Path, output_dir: Path) -> None:
    eval_path = teacher_dir / "evaluation_metrics.csv"
    if not eval_path.exists():
        return
    evaluation = pd.read_csv(eval_path)
    seeds = seed_level(evaluation)
    summary = summarize_with_ci(seeds)
    tests = paired_tests(seeds, TEACHER_PAIRED_COMPARISONS)
    raw_table = raw_shielded_table(seeds)
    seeds.to_csv(output_dir / "teacher_seed_level_metrics.csv", index=False)
    summary.to_csv(output_dir / "teacher_summary_with_ci.csv", index=False)
    tests.to_csv(output_dir / "teacher_paired_wilcoxon_tests.csv", index=False)
    raw_table.to_csv(output_dir / "teacher_raw_vs_shielded.csv", index=False)
    plot_teacher_ablation(summary, output_dir)


def analyze_teacher_diagnostics(diagnostics_dir: Path, output_dir: Path) -> None:
    summary_path = diagnostics_dir / "teacher_diagnostics_summary.csv"
    if not summary_path.exists():
        return

    pd.read_csv(summary_path).to_csv(
        output_dir / "teacher_diagnostics_summary.csv",
        index=False,
    )

    disagreement_path = diagnostics_dir / "teacher_action_disagreement.csv"
    if disagreement_path.exists():
        pd.read_csv(disagreement_path).to_csv(
            output_dir / "teacher_action_disagreement.csv",
            index=False,
        )

    imitation_path = diagnostics_dir / "bc_imitation_accuracy.csv"
    if imitation_path.exists():
        imitation = pd.read_csv(imitation_path)
        imitation.to_csv(output_dir / "bc_imitation_accuracy.csv", index=False)
        required = {"trained_teacher", "evaluated_teacher", "action_accuracy"}
        if required.issubset(imitation.columns):
            matrix = imitation.pivot_table(
                index="trained_teacher",
                columns="evaluated_teacher",
                values="action_accuracy",
                aggfunc="mean",
            )
            fig, axis = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
            image = axis.imshow(matrix.to_numpy(), vmin=0.0, vmax=1.0, cmap="Blues")
            axis.set_xticks(range(len(matrix.columns)))
            axis.set_xticklabels(matrix.columns, rotation=25, ha="right")
            axis.set_yticks(range(len(matrix.index)))
            axis.set_yticklabels(matrix.index)
            axis.set_title("BC imitation accuracy")
            fig.colorbar(image, ax=axis, label="Action accuracy")
            fig.savefig(output_dir / "bc_imitation_accuracy.png", dpi=300)
            plt.close(fig)

    prefinetune_path = diagnostics_dir / "bc_prefinetune_eval.csv"
    if prefinetune_path.exists():
        pd.read_csv(prefinetune_path).to_csv(
            output_dir / "bc_prefinetune_eval.csv",
            index=False,
        )


def analyze_shield_sensitivity(sensitivity_dir: Path, output_dir: Path) -> None:
    summary_path = sensitivity_dir / "summary.csv"
    if not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    summary.to_csv(output_dir / "shield_sensitivity_summary.csv", index=False)
    required = {
        "shielded_avg_sum_rate_mbps_mean",
        "shielded_avg_interference_violation_rate_mean",
        "shield_correction_rate_mean",
    }
    if not required.issubset(summary.columns):
        return
    ranked = summary.copy()
    ranked["meets_low_dependency"] = ranked["shield_correction_rate_mean"] <= 0.15
    ranked["meets_violation_target"] = (
        ranked["shielded_avg_interference_violation_rate_mean"] <= 0.08
    )
    ranked = ranked.sort_values(
        [
            "meets_violation_target",
            "meets_low_dependency",
            "shielded_avg_interference_violation_rate_mean",
            "shielded_avg_sum_rate_mbps_mean",
        ],
        ascending=[False, False, True, False],
    )
    ranked.head(10).to_csv(
        output_dir / "shield_sensitivity_best_configs.csv",
        index=False,
    )

    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    scatter = axis.scatter(
        summary["shielded_avg_interference_violation_rate_mean"],
        summary["shield_correction_rate_mean"],
        c=summary["shielded_avg_sum_rate_mbps_mean"],
        cmap="viridis",
        s=80,
    )
    axis.axvline(0.08, color="#b85c5c", linestyle="--", linewidth=1)
    axis.axhline(0.15, color="#2f6f9f", linestyle="--", linewidth=1)
    axis.set_xlabel("Shielded interference violation")
    axis.set_ylabel("Shield correction rate")
    axis.set_title("Shield sensitivity trade-off")
    fig.colorbar(scatter, ax=axis, label="Shielded sum rate (Mbps)")
    fig.savefig(output_dir / "shield_sensitivity_tradeoff.png", dpi=300)
    plt.close(fig)


def analyze_runtime_scaling(runtime_dir: Path, output_dir: Path) -> None:
    summary_path = runtime_dir / "summary.csv"
    if not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    summary.to_csv(output_dir / "runtime_scaling_summary.csv", index=False)

    required = {
        "num_cells",
        "actor_forward_ms_mean",
        "shield_repair_ms_mean",
        "actor_plus_shield_ms_mean",
        "local_search_ms_mean",
        "greedy_sinr_ms_mean",
    }
    if not required.issubset(summary.columns):
        return

    table = summary[
        [
            "num_cells",
            "actor_forward_ms_mean",
            "shield_repair_ms_mean",
            "actor_plus_shield_ms_mean",
            "local_search_ms_mean",
            "greedy_sinr_ms_mean",
        ]
    ].copy()
    table.to_csv(output_dir / "runtime_scaling_table.csv", index=False)
    write_latex_table(
        table,
        output_dir / "runtime_scaling_table.tex",
        list(table.columns),
    )

    fig, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ordered = summary.sort_values("num_cells")
    axis.plot(
        ordered["num_cells"],
        ordered["actor_plus_shield_ms_mean"],
        marker="o",
        label="Actor+Shield",
    )
    axis.plot(
        ordered["num_cells"],
        ordered["local_search_ms_mean"],
        marker="o",
        label="Local search",
    )
    axis.plot(
        ordered["num_cells"],
        ordered["greedy_sinr_ms_mean"],
        marker="o",
        label="Greedy SINR",
    )
    axis.set_xlabel("Number of cells")
    axis.set_ylabel("Decision time per slot (ms)")
    axis.set_title("Runtime scaling diagnostic")
    axis.legend(fontsize=8)
    fig.savefig(output_dir / "runtime_scaling_decision_time.png", dpi=300)
    plt.close(fig)


def copy_optional_experiment_summary(
    experiment_dir: Path,
    output_dir: Path,
    prefix: str,
) -> None:
    for filename in ["summary.csv", "evaluation_metrics.csv", "training_metrics.csv"]:
        path = experiment_dir / filename
        if path.exists():
            pd.read_csv(path).to_csv(
                output_dir / f"{prefix}_{filename}",
                index=False,
            )


def analyze_shield_local_search_alignment(
    experiment_dir: Path,
    output_dir: Path,
) -> None:
    copy_generated_artifacts(
        experiment_dir,
        output_dir,
        {
            "summary.csv": "shield_local_search_alignment_summary.csv",
            "evaluation_metrics.csv": "shield_local_search_alignment_metrics.csv",
            "training_metrics.csv": "shield_local_search_alignment_training_metrics.csv",
            "alignment_table.csv": "shield_local_search_alignment_table.csv",
            "alignment_table.tex": "shield_local_search_alignment_table.tex",
        },
    )


def summarize_group_with_ci(
    frame: pd.DataFrame,
    group_columns: List[str],
    metric_columns: List[str],
) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(group_columns, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        output = dict(zip(group_columns, keys))
        output["n_seeds"] = int(group["seed"].nunique()) if "seed" in group else len(group)
        for metric in metric_columns:
            if metric not in group:
                continue
            values = group[metric].dropna().astype(float)
            n = len(values)
            mean_value = float(values.mean()) if n else float("nan")
            std_value = float(values.std(ddof=1)) if n > 1 else 0.0
            tcrit = T_CRITICAL_975.get(max(n - 1, 1), 1.96)
            half_width = tcrit * std_value / math.sqrt(n) if n > 1 else 0.0
            output[f"{metric}_mean"] = mean_value
            output[f"{metric}_std"] = std_value
            output[f"{metric}_ci95_low"] = mean_value - half_width
            output[f"{metric}_ci95_high"] = mean_value + half_width
        rows.append(output)
    return pd.DataFrame(rows)


def seed_level_for_posthoc(
    frame: pd.DataFrame,
    group_columns: List[str],
    metric_columns: List[str],
) -> pd.DataFrame:
    available = [metric for metric in metric_columns if metric in frame.columns]
    return (
        frame.groupby([*group_columns, "seed"], as_index=False)[available]
        .mean()
        .sort_values([*group_columns, "seed"])
    )


def paired_test_for_groups(
    seed_frame: pd.DataFrame,
    group_columns: List[str],
    left_selector: Dict[str, object],
    right_selector: Dict[str, object],
    metrics: List[str],
    comparison: str,
) -> List[Dict[str, object]]:
    def select(selector: Dict[str, object]) -> pd.DataFrame:
        selected = seed_frame
        for column, value in selector.items():
            selected = selected[selected[column] == value]
        return selected

    left = select(left_selector)
    right = select(right_selector)
    if left.empty or right.empty:
        return []
    paired = left.merge(right, on="seed", suffixes=("_left", "_right"))
    rows = []
    for metric in metrics:
        left_col = f"{metric}_left"
        right_col = f"{metric}_right"
        if left_col not in paired or right_col not in paired:
            continue
        diff = paired[left_col].astype(float) - paired[right_col].astype(float)
        stats = wilcoxon_signed_rank(
            paired[left_col].astype(float).tolist(),
            paired[right_col].astype(float).tolist(),
        )
        rows.append(
            {
                "comparison": comparison,
                "metric": metric,
                "left_mean": float(paired[left_col].astype(float).mean()),
                "right_mean": float(paired[right_col].astype(float).mean()),
                "mean_delta": float(diff.mean()),
                "std_delta": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                "standardized_delta": float(diff.mean() / diff.std(ddof=1))
                if len(diff) > 1 and float(diff.std(ddof=1)) != 0.0
                else 0.0,
                **stats,
            }
        )
    return rows


def analyze_posthoc_budget_diagnostics(
    policy_dir: Path,
    constraint_dir: Path,
    shield_dir: Path,
    output_dir: Path,
) -> None:
    policy_path = policy_dir / "evaluation_metrics.csv"
    constraint_path = constraint_dir / "evaluation_metrics.csv"
    shield_path = shield_dir / "evaluation_metrics.csv"
    if not (policy_path.exists() and constraint_path.exists() and shield_path.exists()):
        return

    policy = pd.read_csv(policy_path)
    constraint = pd.read_csv(constraint_path)
    shield = pd.read_csv(shield_path)

    policy_metrics = [
        "avg_sum_rate_mbps",
        "avg_interference_violation_rate",
        "avg_total_decision_ms",
        "avg_local_search_change_rate",
    ]
    shield_metrics = [
        "avg_sum_rate_mbps",
        "avg_interference_violation_rate",
        "avg_shield_correction_rate",
        "avg_total_decision_ms",
    ]
    constraint_metrics = [
        "avg_sum_rate_mbps",
        "avg_interference_violation_rate",
        "avg_qos_violation_rate",
        "avg_shield_correction_rate",
    ]

    policy_seed = seed_level_for_posthoc(
        policy,
        ["initializer", "local_search_passes"],
        policy_metrics,
    )
    shield_seed = seed_level_for_posthoc(
        shield,
        ["shield_config_name"],
        shield_metrics,
    )
    constraint_seed = seed_level_for_posthoc(
        constraint,
        ["method"],
        constraint_metrics,
    )

    tests: List[Dict[str, object]] = []
    tests.extend(
        paired_test_for_groups(
            shield_seed,
            ["shield_config_name"],
            {"shield_config_name": "early"},
            {"shield_config_name": "full"},
            shield_metrics,
            "Early-stop shield vs Full shield",
        )
    )
    tests.extend(
        paired_test_for_groups(
            policy_seed,
            ["initializer", "local_search_passes"],
            {"initializer": "actor", "local_search_passes": 2},
            {"initializer": "last", "local_search_passes": 2},
            policy_metrics,
            "Actor-init local search P=2 vs Last-init local search P=2",
        )
    )
    tests.extend(
        paired_test_for_groups(
            constraint_seed,
            ["method"],
            {"method": "mappo_gat_bc_lagrangian"},
            {"method": "mappo_gat_bc"},
            ["avg_sum_rate_mbps", "avg_interference_violation_rate"],
            "Lagrangian raw MAPPO-GAT-BC vs Default raw MAPPO-GAT-BC",
        )
    )
    tests.extend(
        paired_test_for_groups(
            constraint_seed,
            ["method"],
            {"method": "mappo_gat_bc_lagrangian_shielded"},
            {"method": "mappo_gat_bc_shielded"},
            [
                "avg_sum_rate_mbps",
                "avg_interference_violation_rate",
                "avg_shield_correction_rate",
            ],
            "Lagrangian shielded MAPPO-GAT-BC vs Default shielded MAPPO-GAT-BC",
        )
    )
    add_adjusted_p_values(pd.DataFrame(tests)).to_csv(
        output_dir / "posthoc_budget_wilcoxon_tests.csv",
        index=False,
    )

    table_specs = [
        (
            "Full shield",
            "shield",
            shield_seed,
            {"shield_config_name": "full"},
            "avg_shield_correction_rate",
            "avg_total_decision_ms",
        ),
        (
            "Early-stop shield",
            "shield",
            shield_seed,
            {"shield_config_name": "early"},
            "avg_shield_correction_rate",
            "avg_total_decision_ms",
        ),
        (
            "Last-init LS, P=2",
            "local search",
            policy_seed,
            {"initializer": "last", "local_search_passes": 2},
            "avg_local_search_change_rate",
            "avg_total_decision_ms",
        ),
        (
            "Actor-init LS, P=2",
            "local search",
            policy_seed,
            {"initializer": "actor", "local_search_passes": 2},
            "avg_local_search_change_rate",
            "avg_total_decision_ms",
        ),
        (
            "MAPPO-GAT-BC raw",
            "constraint",
            constraint_seed,
            {"method": "mappo_gat_bc"},
            None,
            None,
        ),
        (
            "Lagrangian raw",
            "constraint",
            constraint_seed,
            {"method": "mappo_gat_bc_lagrangian"},
            None,
            None,
        ),
        (
            "Lagrangian+Shield",
            "constraint",
            constraint_seed,
            {"method": "mappo_gat_bc_lagrangian_shielded"},
            "avg_shield_correction_rate",
            None,
        ),
    ]

    rows = []
    for label, diagnostic_type, frame, selector, dependency_metric, time_metric in table_specs:
        selected = frame
        for column, value in selector.items():
            selected = selected[selected[column] == value]
        if selected.empty:
            continue
        summary = summarize_group_with_ci(
            selected,
            ["seed"],
            [
                "avg_sum_rate_mbps",
                "avg_interference_violation_rate",
                "avg_shield_correction_rate",
                "avg_local_search_change_rate",
                "avg_total_decision_ms",
            ],
        )
        rows.append(
            {
                "diagnostic": label,
                "type": diagnostic_type,
                "sum_rate_mbps": float(selected["avg_sum_rate_mbps"].mean()),
                "interference_violation": float(
                    selected["avg_interference_violation_rate"].mean()
                ),
                "dependency": float(selected[dependency_metric].mean())
                if dependency_metric
                else float("nan"),
                "decision_time_ms": float(selected[time_metric].mean())
                if time_metric
                else float("nan"),
                "n_seeds": int(selected["seed"].nunique()),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "posthoc_budget_diagnostics_table.csv", index=False)
    table[
        [
            "diagnostic",
            "sum_rate_mbps",
            "interference_violation",
            "dependency",
            "decision_time_ms",
        ]
    ].to_latex(
        output_dir / "posthoc_budget_diagnostics_table.tex",
        index=False,
        escape=True,
        na_rep="--",
        float_format="%.3f",
    )


def plot_external_summary(
    path: Path,
    x_column: str,
    metric: str,
    title: str,
    xlabel: str,
    output_path: Path,
) -> None:
    if not path.exists():
        return
    frame = pd.read_csv(path)
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    if x_column not in frame.columns or mean_col not in frame.columns:
        return
    fig, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for method, rows in frame.groupby("method"):
        rows = rows.sort_values(x_column)
        axis.errorbar(
            rows[x_column],
            rows[mean_col],
            yerr=rows[std_col] if std_col in rows.columns else None,
            marker="o",
            capsize=3,
            label=display_name(method),
        )
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(metric.replace("avg_", "").replace("_", " "))
    axis.legend(fontsize=8)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def write_comparator_table(
    path: Path,
    group_column: str,
    output_prefix: str,
    output_dir: Path,
) -> None:
    if not path.exists():
        return
    frame = pd.read_csv(path)
    required = {
        group_column,
        "method",
        "avg_sum_rate_mbps_mean",
        "avg_interference_violation_rate_mean",
    }
    if not required.issubset(frame.columns):
        return
    methods = [
        "mappo_gat_bc_shielded",
        "greedy_sinr",
        "interference_local_search",
    ]
    rows = []
    for group_value, group in frame[frame["method"].isin(methods)].groupby(group_column):
        row = {group_column: group_value}
        for method in methods:
            method_rows = group[group["method"] == method]
            if method_rows.empty:
                continue
            item = method_rows.iloc[0]
            prefix = {
                "mappo_gat_bc_shielded": "proposed",
                "greedy_sinr": "greedy",
                "interference_local_search": "local_search",
            }[method]
            row[f"{prefix}_sum_rate_mbps"] = float(item["avg_sum_rate_mbps_mean"])
            row[f"{prefix}_interference_violation"] = float(
                item["avg_interference_violation_rate_mean"]
            )
        rows.append(row)
    output = pd.DataFrame(rows).sort_values(group_column)
    if output.empty:
        return
    output.to_csv(output_dir / f"{output_prefix}.csv", index=False)
    write_latex_table(
        output,
        output_dir / f"{output_prefix}.tex",
        list(output.columns),
    )


def format_mean_ci(mean_value: float, low: float, high: float, digits: int = 3) -> str:
    return f"{mean_value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def write_comparator_ci_table(
    evaluation_path: Path,
    group_column: str,
    output_prefix: str,
    output_dir: Path,
) -> None:
    if not evaluation_path.exists():
        return
    frame = pd.read_csv(evaluation_path)
    required = {
        group_column,
        "method",
        "category",
        "seed",
        "avg_sum_rate_mbps",
        "avg_interference_violation_rate",
    }
    if not required.issubset(frame.columns):
        return
    methods = [
        "mappo_gat_bc_shielded",
        "greedy_sinr",
        "interference_local_search",
    ]
    seed_frame = seed_level(
        frame[frame["method"].isin(methods)],
        group_keys=[group_column],
    )
    summary = summarize_group_with_ci(
        seed_frame,
        [group_column, "method", "category"],
        ["avg_sum_rate_mbps", "avg_interference_violation_rate"],
    )
    rows = []
    for group_value, group in summary.groupby(group_column):
        row: Dict[str, object] = {group_column: group_value}
        for method in methods:
            selected = group[group["method"] == method]
            if selected.empty:
                continue
            item = selected.iloc[0]
            prefix = {
                "mappo_gat_bc_shielded": "proposed",
                "greedy_sinr": "greedy",
                "interference_local_search": "local_search",
            }[method]
            row[f"{prefix}_n_seeds"] = int(item["n_seeds"])
            row[f"{prefix}_sum_rate_mbps_mean_ci"] = format_mean_ci(
                float(item["avg_sum_rate_mbps_mean"]),
                float(item["avg_sum_rate_mbps_ci95_low"]),
                float(item["avg_sum_rate_mbps_ci95_high"]),
            )
            row[f"{prefix}_interference_violation_mean_ci"] = format_mean_ci(
                float(item["avg_interference_violation_rate_mean"]),
                float(item["avg_interference_violation_rate_ci95_low"]),
                float(item["avg_interference_violation_rate_ci95_high"]),
            )
        rows.append(row)
    output = pd.DataFrame(rows).sort_values(group_column)
    if output.empty:
        return
    output.to_csv(output_dir / f"{output_prefix}.csv", index=False)
    output.to_latex(
        output_dir / f"{output_prefix}.tex",
        index=False,
        escape=True,
    )


def write_load_backlog_qos_table(load_summary_path: Path, output_dir: Path) -> None:
    if not load_summary_path.exists():
        return
    frame = pd.read_csv(load_summary_path)
    required = {
        "eval_arrival_lambda",
        "method",
        "avg_queue_backlog_mbits_mean",
        "avg_qos_violation_rate_mean",
        "avg_shield_correction_rate_mean",
    }
    if not required.issubset(frame.columns):
        return
    methods = [
        "mappo_gat_bc_shielded",
        "interference_local_search",
        "greedy_sinr",
        "random_shielded",
    ]
    rows = []
    for _, item in frame[frame["method"].isin(methods)].iterrows():
        method = str(item["method"])
        shield_correction = (
            float(item["avg_shield_correction_rate_mean"])
            if method.endswith("_shielded")
            else float("nan")
        )
        rows.append(
            {
                "eval_arrival_lambda": float(item["eval_arrival_lambda"]),
                "method": display_name(method),
                "queue_backlog_mbits": float(item["avg_queue_backlog_mbits_mean"]),
                "qos_violation": float(item["avg_qos_violation_rate_mean"]),
                "shield_correction": shield_correction,
            }
        )
    output = pd.DataFrame(rows).sort_values(["eval_arrival_lambda", "method"])
    if output.empty:
        return
    output.to_csv(output_dir / "load_backlog_qos_table.csv", index=False)
    output.to_latex(
        output_dir / "load_backlog_qos_table.tex",
        index=False,
        escape=True,
        na_rep="--",
        float_format="%.3f",
    )


def analyze_early_stop_load_validation(experiment_dir: Path, output_dir: Path) -> None:
    summary_path = experiment_dir / "summary.csv"
    table_path = experiment_dir / "early_stop_load_table.csv"
    if not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    summary.to_csv(output_dir / "early_stop_load_summary.csv", index=False)
    if table_path.exists():
        table = pd.read_csv(table_path)
    else:
        required = {
            "eval_arrival_lambda",
            "shield_config_name",
            "avg_sum_rate_mbps_mean",
            "avg_interference_violation_rate_mean",
            "avg_qos_violation_rate_mean",
            "avg_queue_backlog_mbits_mean",
            "avg_shield_correction_rate_mean",
        }
        if not required.issubset(summary.columns):
            return
        rows = []
        for arrival_lambda, group in summary.groupby("eval_arrival_lambda"):
            row: Dict[str, object] = {"eval_arrival_lambda": arrival_lambda}
            for shield_name in ["full", "early"]:
                selected = group[group["shield_config_name"] == shield_name]
                if selected.empty:
                    continue
                item = selected.iloc[0]
                row[f"{shield_name}_sum_rate_mbps"] = float(
                    item["avg_sum_rate_mbps_mean"]
                )
                row[f"{shield_name}_interference_violation"] = float(
                    item["avg_interference_violation_rate_mean"]
                )
                row[f"{shield_name}_qos_violation"] = float(
                    item["avg_qos_violation_rate_mean"]
                )
                row[f"{shield_name}_queue_backlog_mbits"] = float(
                    item["avg_queue_backlog_mbits_mean"]
                )
                row[f"{shield_name}_shield_correction"] = float(
                    item["avg_shield_correction_rate_mean"]
                )
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("eval_arrival_lambda")
    if table.empty:
        return
    table.to_csv(output_dir / "early_stop_load_table.csv", index=False)
    table.to_latex(
        output_dir / "early_stop_load_table.tex",
        index=False,
        escape=True,
        float_format="%.3f",
    )
    evaluation_path = experiment_dir / "evaluation_metrics.csv"
    if not evaluation_path.exists():
        return
    evaluation = pd.read_csv(evaluation_path)
    metrics = [
        "avg_sum_rate_mbps",
        "avg_interference_violation_rate",
        "avg_qos_violation_rate",
        "avg_queue_backlog_mbits",
        "avg_shield_correction_rate",
    ]
    seed_by_load = seed_level_for_posthoc(
        evaluation,
        ["eval_arrival_lambda", "shield_config_name"],
        metrics,
    )
    tests: List[Dict[str, object]] = []
    for arrival_lambda in sorted(seed_by_load["eval_arrival_lambda"].unique()):
        tests.extend(
            paired_test_for_groups(
                seed_by_load,
                ["eval_arrival_lambda", "shield_config_name"],
                {
                    "eval_arrival_lambda": arrival_lambda,
                    "shield_config_name": "early",
                },
                {
                    "eval_arrival_lambda": arrival_lambda,
                    "shield_config_name": "full",
                },
                metrics,
                f"Early-stop vs full shield at lambda={arrival_lambda:g}",
            )
        )
    seed_overall = seed_level_for_posthoc(
        evaluation,
        ["shield_config_name"],
        metrics,
    )
    tests.extend(
        paired_test_for_groups(
            seed_overall,
            ["shield_config_name"],
            {"shield_config_name": "early"},
            {"shield_config_name": "full"},
            metrics,
            "Early-stop vs full shield averaged over loads",
        )
    )
    if tests:
        add_adjusted_p_values(pd.DataFrame(tests)).to_csv(
            output_dir / "early_stop_load_wilcoxon_tests.csv",
            index=False,
        )


def analyze_repair_attribution(experiment_dir: Path, output_dir: Path) -> None:
    file_map = {
        "summary.csv": "repair_attribution_summary.csv",
        "repair_attribution_table.csv": "repair_attribution_table.csv",
        "repair_attribution_table.tex": "repair_attribution_table.tex",
        "attribution_metrics.csv": "repair_attribution_metrics.csv",
    }
    for filename, output_name in file_map.items():
        path = experiment_dir / filename
        if not path.exists():
            continue
        destination = output_dir / output_name
        if path.suffix == ".tex":
            destination.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            pd.read_csv(path).to_csv(destination, index=False)


def copy_generated_artifacts(
    experiment_dir: Path,
    output_dir: Path,
    file_map: Dict[str, str],
) -> None:
    for filename, output_name in file_map.items():
        source = experiment_dir / filename
        if not source.exists():
            continue
        destination = output_dir / output_name
        if source.suffix in {".png", ".pdf"}:
            destination.write_bytes(source.read_bytes())
        elif source.suffix == ".tex":
            destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            pd.read_csv(source).to_csv(destination, index=False)


def analyze_reward_weight_sensitivity(experiment_dir: Path, output_dir: Path) -> None:
    copy_generated_artifacts(
        experiment_dir,
        output_dir,
        {
            "summary.csv": "reward_weight_sensitivity_summary.csv",
            "evaluation_metrics.csv": "reward_weight_sensitivity_metrics.csv",
            "training_metrics.csv": "reward_weight_sensitivity_training_metrics.csv",
            "reward_weight_sensitivity_table.csv": "reward_weight_sensitivity_table.csv",
            "reward_weight_sensitivity_table.tex": "reward_weight_sensitivity_table.tex",
            "reward_weight_sensitivity_tradeoff.png": "reward_weight_sensitivity_tradeoff.png",
        },
    )


def analyze_bc_regularization_sensitivity(
    experiment_dir: Path, output_dir: Path
) -> None:
    copy_generated_artifacts(
        experiment_dir,
        output_dir,
        {
            "summary.csv": "bc_regularization_sensitivity_summary.csv",
            "evaluation_metrics.csv": "bc_regularization_sensitivity_metrics.csv",
            "training_metrics.csv": "bc_regularization_sensitivity_training_metrics.csv",
            "bc_regularization_sensitivity_table.csv": "bc_regularization_sensitivity_table.csv",
            "bc_regularization_sensitivity_table.tex": "bc_regularization_sensitivity_table.tex",
            "bc_regularization_sensitivity.png": "bc_regularization_sensitivity.png",
        },
    )


def analyze_repair_aware_imitation(experiment_dir: Path, output_dir: Path) -> None:
    copy_generated_artifacts(
        experiment_dir,
        output_dir,
        {
            "summary.csv": "repair_aware_imitation_summary.csv",
            "evaluation_metrics.csv": "repair_aware_imitation_metrics.csv",
            "training_metrics.csv": "repair_aware_imitation_training_metrics.csv",
            "repair_imitation_metrics.csv": "repair_aware_imitation_repair_metrics.csv",
            "repair_aware_imitation_table.csv": "repair_aware_imitation_table.csv",
            "repair_aware_imitation_table.tex": "repair_aware_imitation_table.tex",
            "repair_aware_imitation_tradeoff.png": "repair_aware_imitation_tradeoff.png",
        },
    )


def analyze_observation_stress(experiment_dir: Path, output_dir: Path) -> None:
    copy_generated_artifacts(
        experiment_dir,
        output_dir,
        {
            "summary.csv": "observation_stress_summary.csv",
            "evaluation_metrics.csv": "observation_stress_metrics.csv",
            "training_metrics.csv": "observation_stress_training_metrics.csv",
            "observation_stress_table.csv": "observation_stress_table.csv",
            "observation_stress_table.tex": "observation_stress_table.tex",
            "observation_stress_interference.png": "observation_stress_interference.png",
        },
    )


def write_artifact_readme(output_dir: Path) -> None:
    lines = [
        "# Revision Artifacts README",
        "",
        "This directory contains the canonical supplemental artifacts used by the manuscript.",
        "All data are synthetic simulator outputs; no proprietary network traces are used.",
        "",
        "## Core regeneration commands",
        "",
        "```powershell",
        "python -m src.experiments.revision_analysis --output-dir paper/revision_artifacts",
        "python -m src.experiments.reward_weight_sensitivity_experiment --output-dir outputs/reward_weight_sensitivity_v1",
        "python -m src.experiments.bc_regularization_sensitivity_experiment --output-dir outputs/bc_regularization_sensitivity_v1",
        "python -m src.experiments.repair_aware_imitation_experiment --output-dir outputs/repair_aware_imitation_v1",
        "python -m src.experiments.observation_stress_experiment --output-dir outputs/observation_stress_v1",
        "python -m src.experiments.shield_local_search_alignment_experiment --output-dir outputs/shield_local_search_alignment_v1",
        "python -m src.experiments.revision_analysis --reward-weight-dir outputs/reward_weight_sensitivity_v1 --bc-regularization-dir outputs/bc_regularization_sensitivity_v1 --repair-aware-imitation-dir outputs/repair_aware_imitation_v1 --observation-stress-dir outputs/observation_stress_v1 --shield-local-search-alignment-dir outputs/shield_local_search_alignment_v1 --output-dir paper/revision_artifacts",
        "```",
        "",
        "The full 10-seed RL experiments retrain MAPPO-GAT-BC controllers and can take substantially longer than the table-generation pass.",
        "The control rows in the reward-weight, BC-regularization, repair-aware imitation, and observation-stress tables are internal controls from independent diagnostic runs. They should be compared within their own tables rather than treated as exact reproductions of the main full-run table.",
        "",
        "## New supplemental files",
        "",
        "- `reward_weight_sensitivity_table.csv` and `.tex`: compact manuscript table for reward-weight sensitivity.",
        "- `reward_weight_sensitivity_metrics.csv`: seed-level and episode-level reward-weight sensitivity output.",
        "- `bc_regularization_sensitivity_table.csv` and `.tex`: compact manuscript table for retained-BC-regularization sensitivity.",
        "- `bc_regularization_sensitivity_metrics.csv`: seed-level and episode-level retained-BC-regularization sensitivity output.",
        "- `repair_aware_imitation_table.csv` and `.tex`: compact manuscript table for post-shield repair imitation.",
        "- `repair_aware_imitation_metrics.csv`: seed-level and episode-level repair-aware imitation output.",
        "- `repair_aware_imitation_repair_metrics.csv`: repair-label collection and fine-tuning diagnostics.",
        "- `observation_stress_table.csv` and `.tex`: compact manuscript table for noisy/delayed observation stress.",
        "- `observation_stress_metrics.csv`: seed-level and episode-level observation-stress output.",
        "- `shield_local_search_alignment_table.csv` and `.tex`: compact manuscript table for shield/local-search initialization and objective-alignment diagnostics.",
        "- `shield_local_search_alignment_metrics.csv`: seed-level and episode-level output for the alignment diagnostic.",
        "- `artifact_manifest.md`: map from manuscript table/figure claims to canonical artifacts and commands.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_artifact_manifest(output_dir: Path) -> None:
    rows = [
        (
            "Table I: O-RAN-inspired abstraction",
            "paper/latex/main.tex",
            "manual manuscript table",
            "yes",
        ),
        (
            "Table II: hyperparameters",
            "paper/latex/main.tex",
            "manual manuscript table",
            "yes",
        ),
        (
            "Table III: shield pseudocode",
            "paper/latex/main.tex",
            "manual manuscript table",
            "yes",
        ),
        (
            "Table IV: diagnostic protocol",
            "paper/latex/main.tex",
            "manual manuscript table",
            "yes",
        ),
        (
            "Table V: main full-run results",
            "paper/revision_artifacts/main_summary_with_ci.csv",
            "python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts",
            "yes",
        ),
        (
            "Supplement: main paired tests with adjusted p-values",
            "paper/revision_artifacts/paired_wilcoxon_tests.csv",
            "python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Fig. 1: shield correction comparison",
            "paper/revision_artifacts/main_summary_with_ci.csv",
            "python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts",
            "yes",
        ),
        (
            "Fig. 2: raw-vs-shielded decomposition",
            "paper/revision_artifacts/raw_vs_shielded_decomposition.csv",
            "python -m src.experiments.revision_analysis --main-dir outputs/major_revision_v2 --output-dir paper/revision_artifacts",
            "yes",
        ),
        (
            "Table VI: runtime scaling",
            "paper/revision_artifacts/runtime_scaling_table.csv",
            "python -m src.experiments.runtime_scaling_experiment --output-dir outputs/runtime_scaling_v1",
            "yes",
        ),
        (
            "Table VII: post-hoc budget diagnostics",
            "paper/revision_artifacts/posthoc_budget_diagnostics_table.csv",
            "python -m src.experiments.revision_analysis --policy-init-local-search-dir outputs/policy_initialized_local_search_v1 --constraint-aware-dir outputs/constraint_aware_v1 --shield-bottleneck-dir outputs/shield_bottleneck_v1 --output-dir paper/revision_artifacts",
            "yes",
        ),
        (
            "Table VIII: shield/local-search alignment diagnostic",
            "paper/revision_artifacts/shield_local_search_alignment_table.csv",
            "python -m src.experiments.shield_local_search_alignment_experiment --output-dir outputs/shield_local_search_alignment_v1",
            "yes",
        ),
        (
            "Fig. 3: teacher ablation",
            "paper/revision_artifacts/teacher_summary_with_ci.csv",
            "python -m src.experiments.teacher_ablation_experiment --output-dir outputs/teacher_ablation_v1",
            "yes",
        ),
        (
            "Fig. 4: shield sensitivity",
            "paper/revision_artifacts/shield_sensitivity_summary.csv",
            "python -m src.experiments.shield_sensitivity_experiment --output-dir outputs/shield_sensitivity_v1",
            "yes",
        ),
        (
            "Table IX: reward-weight sensitivity",
            "paper/revision_artifacts/reward_weight_sensitivity_table.csv",
            "python -m src.experiments.reward_weight_sensitivity_experiment --output-dir outputs/reward_weight_sensitivity_v1",
            "yes",
        ),
        (
            "Supplement: reward-weight sensitivity details",
            "paper/revision_artifacts/reward_weight_sensitivity_metrics.csv",
            "python -m src.experiments.revision_analysis --reward-weight-dir outputs/reward_weight_sensitivity_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Table X: BC-regularization sensitivity",
            "paper/revision_artifacts/bc_regularization_sensitivity_table.csv",
            "python -m src.experiments.bc_regularization_sensitivity_experiment --output-dir outputs/bc_regularization_sensitivity_v1",
            "yes",
        ),
        (
            "Supplement: BC-regularization sensitivity details",
            "paper/revision_artifacts/bc_regularization_sensitivity_metrics.csv",
            "python -m src.experiments.revision_analysis --bc-regularization-dir outputs/bc_regularization_sensitivity_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Table XI: repair-aware imitation pilot",
            "paper/revision_artifacts/repair_aware_imitation_table.csv",
            "python -m src.experiments.repair_aware_imitation_experiment --output-dir outputs/repair_aware_imitation_v1",
            "yes",
        ),
        (
            "Supplement: repair-aware imitation details",
            "paper/revision_artifacts/repair_aware_imitation_metrics.csv",
            "python -m src.experiments.revision_analysis --repair-aware-imitation-dir outputs/repair_aware_imitation_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Table XII: topology comparator",
            "paper/revision_artifacts/topology_comparator_table.csv",
            "python -m src.experiments.generalization_experiment --output-dir outputs/generalization_cells_full_v1",
            "yes",
        ),
        (
            "Supplement: topology comparator with 95% CI",
            "paper/revision_artifacts/topology_comparator_table_with_ci.csv",
            "python -m src.experiments.revision_analysis --generalization-dir outputs/generalization_cells_full_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Supplement: topology sum-rate transfer",
            "paper/revision_artifacts/topology_scaling_sum_rate.png",
            "python -m src.experiments.revision_analysis --generalization-dir outputs/generalization_cells_full_v1 --output-dir paper/revision_artifacts",
            "no; topology table is retained in PDF",
        ),
        (
            "Table XIII: load comparator",
            "paper/revision_artifacts/load_comparator_table.csv",
            "python -m src.experiments.load_sensitivity_experiment --output-dir outputs/load_sensitivity_full_v1",
            "yes",
        ),
        (
            "Supplement: load comparator with 95% CI",
            "paper/revision_artifacts/load_comparator_table_with_ci.csv",
            "python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Supplement: load shield correction figure",
            "paper/revision_artifacts/load_sensitivity_shield_correction.png",
            "python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts",
            "no; summarized in load-sensitivity text",
        ),
        (
            "Supplement: load backlog/QoS table",
            "paper/revision_artifacts/load_backlog_qos_table.csv",
            "python -m src.experiments.revision_analysis --load-dir outputs/load_sensitivity_full_v1 --output-dir paper/revision_artifacts",
            "no",
        ),
        (
            "Supplement: early-stop load validation",
            "paper/revision_artifacts/early_stop_load_table.csv",
            "python -m src.experiments.early_stop_load_validation_experiment --output-dir outputs/early_stop_load_validation_v1",
            "no; supplemental diagnostic",
        ),
        (
            "Supplement: early-stop load Wilcoxon tests",
            "paper/revision_artifacts/early_stop_load_wilcoxon_tests.csv",
            "python -m src.experiments.revision_analysis --early-stop-load-dir outputs/early_stop_load_validation_v1 --output-dir paper/revision_artifacts",
            "no; supplemental diagnostic",
        ),
        (
            "Repair-attribution diagnostic paragraph",
            "paper/revision_artifacts/repair_attribution_table.csv",
            "python -m src.experiments.repair_attribution_experiment --output-dir outputs/repair_attribution_v1",
            "yes; summarized in text, full table is supplemental",
        ),
        (
            "Table XIV: observation stress diagnostic",
            "paper/revision_artifacts/observation_stress_table.csv",
            "python -m src.experiments.observation_stress_experiment --output-dir outputs/observation_stress_v1",
            "yes",
        ),
        (
            "Supplement: observation stress details",
            "paper/revision_artifacts/observation_stress_metrics.csv",
            "python -m src.experiments.revision_analysis --observation-stress-dir outputs/observation_stress_v1 --output-dir paper/revision_artifacts",
            "no; supplemental statistics",
        ),
        (
            "Supplemental artifact README",
            "paper/revision_artifacts/README.md",
            "python -m src.experiments.revision_analysis --output-dir paper/revision_artifacts",
            "no",
        ),
    ]
    lines = [
        "# Revision Artifact Manifest",
        "",
        "This manifest maps manuscript evidence to canonical generated artifacts.",
        "",
        "| Manuscript item | Canonical artifact | Regeneration command | In PDF |",
        "|---|---|---|---|",
    ]
    for item, artifact, command, in_pdf in rows:
        lines.append(f"| {item} | `{artifact}` | `{command}` | {in_pdf} |")
    lines.extend(
        [
            "",
            "The full canonical bundle is regenerated by running `python -m src.experiments.revision_analysis` with the experiment directories used in the manuscript.",
            "The control rows in the reward-weight, BC-regularization, repair-aware imitation, and observation-stress diagnostics are internal controls from independent runs and should be compared within their respective diagnostic protocols, not as exact reruns of Table V.",
        ]
    )
    (output_dir / "artifact_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.main_dir / "evaluation_metrics.csv"
    if not eval_path.exists():
        raise FileNotFoundError(f"evaluation_metrics.csv not found: {eval_path}")

    evaluation = pd.read_csv(eval_path)
    seeds = seed_level(evaluation)
    summary = summarize_with_ci(seeds)
    tests = paired_tests(seeds)
    raw_table = raw_shielded_table(seeds)

    seeds.to_csv(args.output_dir / "main_seed_level_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "main_summary_with_ci.csv", index=False)
    tests.to_csv(args.output_dir / "paired_wilcoxon_tests.csv", index=False)
    raw_table.to_csv(args.output_dir / "raw_vs_shielded_decomposition.csv", index=False)

    write_latex_table(
        summary,
        args.output_dir / "main_summary_with_ci.tex",
        [
            "display_name",
            "n_seeds",
            "avg_sum_rate_mbps_mean",
            "avg_sum_rate_mbps_ci95_low",
            "avg_sum_rate_mbps_ci95_high",
            "avg_interference_violation_rate_mean",
            "avg_interference_violation_rate_ci95_low",
            "avg_interference_violation_rate_ci95_high",
            "avg_shield_correction_rate_mean",
        ],
    )
    write_latex_table(
        raw_table,
        args.output_dir / "raw_vs_shielded_decomposition.tex",
        [
            "method_family",
            "raw_avg_sum_rate_mbps",
            "shielded_avg_sum_rate_mbps",
            "delta_avg_sum_rate_mbps",
            "raw_avg_interference_violation_rate",
            "shielded_avg_interference_violation_rate",
            "delta_avg_interference_violation_rate",
            "shielded_avg_shield_correction_rate",
        ],
    )

    plot_raw_shielded(raw_table, args.output_dir)
    plot_shield_correction(summary, args.output_dir)
    plot_external_summary(
        args.generalization_dir / "summary.csv",
        "eval_num_cells",
        "avg_sum_rate_mbps",
        "Topology scaling: sum rate",
        "Number of cells",
        args.output_dir / "topology_scaling_sum_rate.png",
    )
    plot_external_summary(
        args.generalization_dir / "summary.csv",
        "eval_num_cells",
        "avg_interference_violation_rate",
        "Topology scaling: interference violation",
        "Number of cells",
        args.output_dir / "topology_scaling_interference.png",
    )
    plot_external_summary(
        args.load_dir / "summary.csv",
        "eval_arrival_lambda",
        "avg_sum_rate_mbps",
        "Load sensitivity: sum rate",
        "Traffic arrival rate",
        args.output_dir / "load_sensitivity_sum_rate.png",
    )
    plot_external_summary(
        args.load_dir / "summary.csv",
        "eval_arrival_lambda",
        "avg_shield_correction_rate",
        "Load sensitivity: shield correction",
        "Traffic arrival rate",
        args.output_dir / "load_sensitivity_shield_correction.png",
    )
    write_comparator_table(
        args.generalization_dir / "summary.csv",
        "eval_num_cells",
        "topology_comparator_table",
        args.output_dir,
    )
    write_comparator_ci_table(
        args.generalization_dir / "evaluation_metrics.csv",
        "eval_num_cells",
        "topology_comparator_table_with_ci",
        args.output_dir,
    )
    write_comparator_table(
        args.load_dir / "summary.csv",
        "eval_arrival_lambda",
        "load_comparator_table",
        args.output_dir,
    )
    write_comparator_ci_table(
        args.load_dir / "evaluation_metrics.csv",
        "eval_arrival_lambda",
        "load_comparator_table_with_ci",
        args.output_dir,
    )
    write_load_backlog_qos_table(args.load_dir / "summary.csv", args.output_dir)
    analyze_teacher_ablation(args.teacher_dir, args.output_dir)
    analyze_teacher_diagnostics(args.teacher_diagnostics_dir, args.output_dir)
    analyze_shield_sensitivity(args.shield_sensitivity_dir, args.output_dir)
    analyze_runtime_scaling(args.runtime_dir, args.output_dir)
    analyze_early_stop_load_validation(args.early_stop_load_dir, args.output_dir)
    analyze_repair_attribution(args.repair_attribution_dir, args.output_dir)
    analyze_reward_weight_sensitivity(args.reward_weight_dir, args.output_dir)
    analyze_bc_regularization_sensitivity(
        args.bc_regularization_dir, args.output_dir
    )
    analyze_repair_aware_imitation(
        args.repair_aware_imitation_dir, args.output_dir
    )
    analyze_observation_stress(args.observation_stress_dir, args.output_dir)
    analyze_shield_local_search_alignment(
        args.shield_local_search_alignment_dir,
        args.output_dir,
    )
    copy_optional_experiment_summary(
        args.policy_init_local_search_dir,
        args.output_dir,
        "policy_initialized_local_search",
    )
    copy_optional_experiment_summary(
        args.constraint_aware_dir,
        args.output_dir,
        "constraint_aware",
    )
    copy_optional_experiment_summary(
        args.shield_bottleneck_dir,
        args.output_dir,
        "shield_bottleneck",
    )
    analyze_posthoc_budget_diagnostics(
        args.policy_init_local_search_dir,
        args.constraint_aware_dir,
        args.shield_bottleneck_dir,
        args.output_dir,
    )
    write_artifact_readme(args.output_dir)
    write_artifact_manifest(args.output_dir)
    print(f"Revision artifacts written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
