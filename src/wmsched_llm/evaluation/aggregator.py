"""Aggregate experiment results using the canonical paper metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import MetricsCalculator


METRIC_ALIASES = {
    "jssr": "joint_satisfaction_success_rate",
    "quality_mean": "task_quality",
    "latency_p95_ms": "p95_end_to_end_latency_ms",
}


class ResultAggregator:
    """Aggregate repeated runs without weakening JSSR semantics."""

    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        self.results: list[dict] = []

    def load_results(self, pattern: str = "*.json") -> int:
        self.results = []
        for path in sorted(self.results_dir.glob(pattern)):
            try:
                self.results.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[Aggregator] Error loading {path}: {exc}")
        print(f"[Aggregator] Loaded {len(self.results)} result files")
        return len(self.results)

    @staticmethod
    def _primary_metrics(result: dict) -> dict[str, float]:
        threshold = float(result.get("quality_threshold", 0.7))
        return MetricsCalculator().compute_primary(result.get("outcomes", []), threshold)

    @classmethod
    def _metric_value(cls, result: dict, metric: str) -> float:
        canonical = METRIC_ALIASES.get(metric, metric)
        primary = cls._primary_metrics(result)
        if canonical not in primary:
            raise ValueError(f"Unsupported metric: {metric}")
        return float(primary[canonical])

    def aggregate_by_method(self) -> pd.DataFrame:
        rows = []
        for result in self.results:
            outcomes = result.get("outcomes", [])
            if not outcomes:
                continue
            primary = self._primary_metrics(result)
            rows.append({
                "method": result.get("method_name", "unknown"),
                "dataset": result.get("dataset_name", "unknown"),
                "scenario": result.get("scenario", "unknown"),
                "num_requests": len(outcomes),
                "num_errors": sum(bool(outcome.get("error")) for outcome in outcomes),
                "quality_mean": primary["task_quality"],
                "latency_p95_ms": primary["p95_end_to_end_latency_ms"],
                "jssr": primary["joint_satisfaction_success_rate"],
            })
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        return frame.groupby("method").agg({
            "num_requests": "sum",
            "num_errors": "sum",
            "quality_mean": ["mean", "std"],
            "latency_p95_ms": ["mean", "std"],
            "jssr": ["mean", "std"],
        })

    def compare_methods(self, metric: str = "jssr", baseline: str = "routellm") -> pd.DataFrame:
        method_values: dict[str, list[float]] = {}
        for result in self.results:
            if result.get("outcomes"):
                method_values.setdefault(result.get("method_name", "unknown"), []).append(
                    self._metric_value(result, metric)
                )
        baseline_values = method_values.get(baseline)
        if not baseline_values:
            raise ValueError(f"Baseline has no valid runs: {baseline}")
        baseline_mean = float(np.mean(baseline_values))
        rows = []
        for method, values in method_values.items():
            mean_value = float(np.mean(values))
            relative = 0.0 if baseline_mean == 0 else (mean_value / baseline_mean - 1.0) * 100.0
            rows.append({
                "method": method,
                f"{metric}_mean": mean_value,
                f"{metric}_std": float(np.std(values)),
                f"improvement_over_{baseline}_%": relative,
            })
        canonical = METRIC_ALIASES.get(metric, metric)
        return pd.DataFrame(rows).sort_values(
            f"{metric}_mean", ascending=canonical == "p95_end_to_end_latency_ms"
        )

    def statistical_significance(
        self, method_a: str, method_b: str, metric: str = "jssr"
    ) -> Dict:
        values = {method_a: [], method_b: []}
        for result in self.results:
            method = result.get("method_name", "unknown")
            if method in values and result.get("outcomes"):
                values[method].append(self._metric_value(result, metric))
        if len(values[method_a]) < 2 or len(values[method_b]) < 2:
            return {
                "statistic": None,
                "p_value": None,
                "significant": False,
                "message": "Insufficient data for statistical test",
            }
        statistic, p_value = stats.ttest_ind(values[method_a], values[method_b])
        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant": bool(p_value < 0.05),
            "method_a_mean": float(np.mean(values[method_a])),
            "method_b_mean": float(np.mean(values[method_b])),
            "message": f"{'Significant' if p_value < 0.05 else 'Not significant'} at alpha=0.05",
        }

    def export_csv(self, output_path: Path) -> None:
        frame = self.aggregate_by_method()
        if frame.empty:
            raise ValueError("No result rows to export")
        frame.to_csv(output_path)

    def export_latex_table(
        self, output_path: Path, metrics: List[str] | None = None
    ) -> None:
        metrics = metrics or ["jssr", "quality_mean", "latency_p95_ms"]
        methods: dict[str, list[dict[str, float]]] = {}
        for result in self.results:
            if result.get("outcomes"):
                methods.setdefault(result.get("method_name", "unknown"), []).append(
                    {metric: self._metric_value(result, metric) for metric in metrics}
                )
        lines = [
            "\\begin{table}[t]", "\\centering",
            "\\begin{tabular}{l" + "c" * len(metrics) + "}", "\\toprule",
            "Method & " + " & ".join(metrics) + " \\\\", "\\midrule",
        ]
        for method, runs in sorted(methods.items()):
            cells = []
            for metric in metrics:
                values = [run[metric] for run in runs]
                cells.append(f"${np.mean(values):.3f} \\pm {np.std(values):.3f}$")
            lines.append(method + " & " + " & ".join(cells) + " \\\\")
        lines.extend([
            "\\bottomrule", "\\end{tabular}",
            "\\caption{Performance comparison across methods.}", "\\end{table}",
        ])
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
