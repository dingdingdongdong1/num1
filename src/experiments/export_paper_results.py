from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


DISPLAY_NAMES: Dict[str, str] = {
    "random": "Random",
    "random_shielded": "Random+Shield",
    "static_reuse": "Static reuse",
    "static_reuse_shielded": "Static+Shield",
    "greedy_sinr": "Greedy SINR",
    "greedy_sinr_shielded": "Greedy+Shield",
    "independent_dqn": "Independent DQN",
    "independent_dqn_shielded": "DQN+Shield",
    "independent_ppo": "Independent PPO",
    "independent_ppo_shielded": "PPO+Shield",
    "mappo_gat": "MAPPO-GAT",
    "mappo_gat_shielded": "MAPPO-GAT+Shield",
    "mappo_gat_bc": "MAPPO-GAT-BC",
    "mappo_gat_bc_shielded": "MAPPO-GAT-BC+Shield",
    "dsatur_coloring": "DSATUR coloring",
    "dsatur_coloring_shielded": "DSATUR+Shield",
    "interference_local_search": "Interference local search",
    "interference_local_search_shielded": "Local search+Shield",
}

METHOD_ORDER = [
    "greedy_sinr",
    "random_shielded",
    "mappo_gat_bc_shielded",
    "dsatur_coloring",
    "interference_local_search",
    "independent_dqn_shielded",
    "mappo_gat_shielded",
    "mappo_gat_bc",
    "static_reuse",
    "random",
    "independent_dqn",
    "mappo_gat",
]

TABLE_METRICS = [
    ("avg_sum_rate_mbps", "Sum rate (Mbps)"),
    ("avg_queue_backlog_mbits", "Queue backlog (Mbits)"),
    ("avg_jain_fairness", "Jain fairness"),
    ("avg_interference_violation_rate", "Interference violation"),
    ("avg_qos_violation_rate", "QoS violation"),
    ("avg_shield_correction_rate", "Shield correction"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export paper-ready tables and figures from comparison outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/pilot_batch_v1"),
        help="Directory containing summary.csv and optional training_metrics.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for paper-ready artifacts. Defaults to <input-dir>/paper_artifacts.",
    )
    return parser.parse_args()


def order_summary(summary: pd.DataFrame) -> pd.DataFrame:
    order = {method: idx for idx, method in enumerate(METHOD_ORDER)}
    frame = summary.copy()
    frame["display_name"] = frame["method"].map(DISPLAY_NAMES).fillna(frame["method"])
    frame["_order"] = frame["method"].map(order).fillna(len(order)).astype(int)
    return frame.sort_values(["_order", "method"]).drop(columns=["_order"])


def mean_std_text(row: pd.Series, metric: str, decimals: int = 3) -> str:
    mean = float(row[f"{metric}_mean"])
    std = float(row.get(f"{metric}_std", 0.0))
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def build_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    for _, row in order_summary(summary).iterrows():
        output = {
            "Method": row["display_name"],
            "Category": row["category"],
        }
        for metric, label in TABLE_METRICS:
            if f"{metric}_mean" in row.index:
                output[label] = mean_std_text(row, metric)
        rows.append(output)
    return pd.DataFrame(rows)


def write_markdown_table(table: pd.DataFrame, path: Path) -> None:
    path.write_text(dataframe_to_markdown(table), encoding="utf-8")


def dataframe_to_markdown(table: pd.DataFrame) -> str:
    headers = [str(column) for column in table.columns]
    rows = [[str(value) for value in row] for row in table.to_numpy()]
    widths = [
        max(len(headers[idx]), *(len(row[idx]) for row in rows))
        for idx in range(len(headers))
    ]

    def fmt_row(values: List[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[idx]) for idx, value in enumerate(values)
        ) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    lines = [fmt_row(headers), separator]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def write_latex_table(table: pd.DataFrame, path: Path) -> None:
    latex = table.to_latex(index=False, escape=True)
    path.write_text(latex, encoding="utf-8")


def color_for_category(category: str) -> str:
    if category == "rl_shielded":
        return "#2f6f9f"
    if category == "rl":
        return "#4f8f5f"
    return "#6f7f8f"


def plot_main(summary: pd.DataFrame, output_dir: Path) -> None:
    frame = order_summary(summary)
    names = frame["display_name"].tolist()
    colors = [color_for_category(category) for category in frame["category"]]
    specs = [
        ("avg_sum_rate_mbps", "Sum rate", "Mbps", None),
        (
            "avg_interference_violation_rate",
            "Interference violation",
            "Rate",
            (0.0, 1.05),
        ),
        ("avg_qos_violation_rate", "QoS violation", "Rate", (0.0, 0.25)),
        ("avg_jain_fairness", "Jain fairness", "", (0.8, 1.01)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, (metric, title, ylabel, ylim) in zip(axes.ravel(), specs):
        axis.bar(
            names,
            frame[f"{metric}_mean"],
            yerr=frame[f"{metric}_std"].fillna(0.0),
            color=colors,
            capsize=3,
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        if ylim is not None:
            axis.set_ylim(*ylim)
    fig.savefig(output_dir / "paper_fig_main_performance.png", dpi=300)
    plt.close(fig)


def plot_shield_dependency(summary: pd.DataFrame, output_dir: Path) -> None:
    frame = order_summary(summary)
    frame = frame[frame["method"].str.endswith("_shielded")].copy()
    if frame.empty:
        return
    names = frame["display_name"].tolist()
    fig, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    axis.bar(
        names,
        frame["avg_shield_correction_rate_mean"],
        yerr=frame["avg_shield_correction_rate_std"].fillna(0.0),
        color="#2f6f9f",
        capsize=3,
    )
    axis.set_title("Safety shield correction rate")
    axis.set_ylabel("Fraction of corrected actions")
    axis.set_ylim(0.0, 1.0)
    axis.tick_params(axis="x", rotation=30)
    fig.savefig(output_dir / "paper_fig_shield_dependency.png", dpi=300)
    plt.close(fig)


def plot_training_curves(input_dir: Path, output_dir: Path) -> None:
    path = input_dir / "training_metrics.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if frame.empty or "avg_sum_rate_mbps" not in frame.columns:
        return
    grouped = (
        frame.groupby(["method", "episode"], as_index=False)["avg_sum_rate_mbps"]
        .mean()
        .sort_values(["method", "episode"])
    )
    fig, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    for method, rows in grouped.groupby("method"):
        label = DISPLAY_NAMES.get(method, method)
        axis.plot(rows["episode"], rows["avg_sum_rate_mbps"], label=label)
    axis.set_title("Training throughput trend")
    axis.set_xlabel("Episode")
    axis.set_ylabel("Average sum rate (Mbps)")
    axis.legend(fontsize=8)
    fig.savefig(output_dir / "paper_fig_training_curves.png", dpi=300)
    plt.close(fig)


def write_brief(summary: pd.DataFrame, table: pd.DataFrame, output_dir: Path) -> None:
    top = order_summary(summary).sort_values("avg_sum_rate_mbps_mean", ascending=False)
    best = top.iloc[0]
    bc = summary[summary["method"] == "mappo_gat_bc"]
    bc_shielded = summary[summary["method"] == "mappo_gat_bc_shielded"]
    random_shielded = summary[summary["method"] == "random_shielded"]
    lines = [
        "# Pilot Batch v1 Result Brief",
        "",
        f"- Best mean sum rate: {DISPLAY_NAMES.get(best['method'], best['method'])} "
        f"({best['avg_sum_rate_mbps_mean']:.3f} Mbps).",
    ]
    if not bc.empty and not bc_shielded.empty:
        lines.append(
            f"- MAPPO-GAT-BC improves from {bc.iloc[0]['avg_sum_rate_mbps_mean']:.3f} Mbps "
            f"without shield to {bc_shielded.iloc[0]['avg_sum_rate_mbps_mean']:.3f} Mbps "
            "with shield."
        )
        lines.append(
            f"- MAPPO-GAT-BC+Shield correction rate: "
            f"{bc_shielded.iloc[0]['avg_shield_correction_rate_mean']:.3f}."
        )
    if not random_shielded.empty:
        lines.append(
            f"- Random+Shield correction rate: "
            f"{random_shielded.iloc[0]['avg_shield_correction_rate_mean']:.3f}; "
            "this is an important baseline for attributing gains."
        )
    lines.extend(["", "## Table", "", dataframe_to_markdown(table), ""])
    (output_dir / "result_brief.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir / "paper_artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = input_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found: {summary_path}")
    summary = pd.read_csv(summary_path)
    table = build_table(summary)
    write_markdown_table(table, output_dir / "paper_table.md")
    write_latex_table(table, output_dir / "paper_table.tex")
    plot_main(summary, output_dir)
    plot_shield_dependency(summary, output_dir)
    plot_training_curves(input_dir, output_dir)
    write_brief(summary, table, output_dir)
    print(f"Paper artifacts exported to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
