"""Automated model evaluation gate and MLflow champion/previous alias manager."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

MODEL_NAME = "quietwatch-flag-head"


def evaluate_gate(
    metrics: dict,
    gate_cfg: dict,
    benchmark: dict | None = None,
) -> tuple[bool, list[str]]:
    """Check candidate metrics against params.yaml thresholds and optional production benchmark."""
    reasons: list[str] = []
    min_f1 = float(gate_cfg.get("min_f1", 0.90))
    max_fpr = float(gate_cfg.get("max_fpr", 0.10))
    max_latency = float(gate_cfg.get("max_latency_ms", 250.0))

    f1 = float(metrics.get("f1", 0.0))
    fpr = float(metrics.get("false_positive_rate", 1.0))
    latency = float(metrics.get("latency_ms", 1e9))

    if f1 < min_f1:
        reasons.append(f"f1={f1:.4f} < min_f1={min_f1:.4f}")
    if fpr > max_fpr:
        reasons.append(f"false_positive_rate={fpr:.4f} > max_fpr={max_fpr:.4f}")
    if latency > max_latency:
        reasons.append(f"latency_ms={latency:.2f} > max_latency_ms={max_latency:.2f}")

    if benchmark is not None:
        bench_f1 = float(benchmark.get("f1", 0.0))
        bench_fpr = float(benchmark.get("false_positive_rate", 1.0))
        if f1 < bench_f1 - 0.02:
            reasons.append(f"f1={f1:.4f} regressed vs benchmark={bench_f1:.4f}")
        if fpr > bench_fpr + 0.02:
            reasons.append(f"fpr={fpr:.4f} regressed vs benchmark={bench_fpr:.4f}")

    return len(reasons) == 0, reasons


def promote_model(version: str) -> None:
    """Promote MLflow model version to 'champion' and demote old champion to 'previous'."""
    from mlflow import MlflowClient
    from src.mlflow_utils import configure_mlflow

    configure_mlflow("QuietWatch")
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(MODEL_NAME, "champion")
        if str(current.version) != str(version):
            client.set_registered_model_alias(MODEL_NAME, "previous", current.version)
            print(f"Demoted {MODEL_NAME} v{current.version} -> alias 'previous'")
    except Exception:
        pass
    client.set_registered_model_alias(MODEL_NAME, "champion", str(version))
    print(f"Promoted {MODEL_NAME} v{version} -> alias 'champion'")


def rollback_model() -> None:
    """Roll back MLflow 'champion' alias to the 'previous' registered version."""
    from mlflow import MlflowClient
    from src.mlflow_utils import configure_mlflow

    configure_mlflow("QuietWatch")
    client = MlflowClient()
    prev = client.get_model_version_by_alias(MODEL_NAME, "previous")
    client.set_registered_model_alias(MODEL_NAME, "champion", prev.version)
    print(f"Rolled back {MODEL_NAME} alias 'champion' -> v{prev.version}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QuietWatch evaluation gate and MLflow promotion/rollback.")
    p.add_argument("--metrics", type=Path, default=Path("metrics.json"), help="Path to metrics JSON.")
    p.add_argument("--benchmark", type=Path, default=None, help="Optional production benchmark metrics JSON.")
    p.add_argument("--params", type=Path, default=Path("params.yaml"), help="Path to params.yaml.")
    p.add_argument("--promote-version", type=str, default=None, help="Optional MLflow version to promote on pass.")
    p.add_argument("--rollback", action="store_true", help="Roll back MLflow champion alias to previous version.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.rollback:
        rollback_model()
        return 0

    params = yaml.safe_load(args.params.read_text())
    gate_cfg = params.get("gate", {})
    metrics = json.loads(args.metrics.read_text())
    benchmark = json.loads(args.benchmark.read_text()) if args.benchmark and args.benchmark.exists() else None

    ok, reasons = evaluate_gate(metrics, gate_cfg, benchmark=benchmark)
    if ok:
        print(
            f"GATE PASSED ({args.metrics}): f1={metrics.get('f1')}, "
            f"fpr={metrics.get('false_positive_rate')}, latency_ms={metrics.get('latency_ms')}"
        )
        if args.promote_version:
            promote_model(args.promote_version)
        return 0

    print(f"GATE FAILED ({args.metrics}): " + "; ".join(reasons))
    return 1


if __name__ == "__main__":
    sys.exit(main())
