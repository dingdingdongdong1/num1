from __future__ import annotations

from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List

import pandas as pd


SUMMARY_KEYS = [
    "avg_sum_rate_mbps",
    "avg_served_mbits",
    "avg_queue_backlog_mbits",
    "avg_mean_queue_bits",
    "avg_jain_fairness",
    "avg_qos_violation_rate",
    "avg_interference_violation_rate",
    "avg_switching_rate",
    "avg_mean_sinr_db",
    "avg_reward",
]


def average_step_metrics(step_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not step_metrics:
        raise ValueError("step_metrics is empty")

    def avg(key: str) -> float:
        return float(mean(float(item[key]) for item in step_metrics))

    return {
        "avg_sum_rate_mbps": avg("sum_rate_mbps"),
        "avg_served_mbits": avg("served_mbits"),
        "avg_queue_backlog_mbits": avg("queue_backlog_mbits"),
        "avg_mean_queue_bits": avg("mean_queue_bits"),
        "avg_jain_fairness": avg("jain_fairness"),
        "avg_qos_violation_rate": avg("qos_violation_rate"),
        "avg_interference_violation_rate": avg("interference_violation_rate"),
        "avg_switching_rate": avg("switching_rate"),
        "avg_mean_sinr_db": avg("mean_sinr_db"),
        "avg_reward": avg("reward"),
    }


def summarize_by_policy(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    policies = sorted({str(row["policy"]) for row in rows})
    summary = []
    for policy in policies:
        policy_rows = [row for row in rows if row["policy"] == policy]
        output: Dict[str, float] = {"policy": policy, "episodes": len(policy_rows)}
        for key in SUMMARY_KEYS:
            values = [float(row[key]) for row in policy_rows]
            output[f"{key}_mean"] = float(mean(values))
            output[f"{key}_std"] = float(stdev(values)) if len(values) > 1 else 0.0
        summary.append(output)
    return summary


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
