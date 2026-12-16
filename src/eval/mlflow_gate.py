"""Automated CI/CD Eval Gate & MLflow Model Registry Promoter (ADR/004 & Phase 5).

Supports two unified, zero-mock evaluation modes sharing identical strict rules:
  1. `--source reports`: Validates git-tracked `reports/full/*.json` directly (GitHub Actions CI).
  2. `--source mlflow`:  Reads candidate run / `@Staging` Registered Model version from local
     `./mlruns` or remote `MLFLOW_TRACKING_URI`, and promotes `@Production` alias on pass.

Use `--sync-from-reports` first to register verified `reports/full/*.json` into MLflow `@Staging`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlflow
import yaml
from mlflow.tracking import MlflowClient

DEFAULT_THRESHOLDS_PATH = Path("configs/eval_gate_thresholds.yaml")
DEFAULT_TABLE1_PATH = Path("reports/full/phase3_table1_extraction.json")
DEFAULT_TABLE2_PATH = Path("reports/full/phase3_table2_vllm_serving.json")
DEFAULT_LOADTEST_PATH = Path("reports/full/phase4_loadtest.json")
DEFAULT_EXPERIMENT_NAME = "findoc-vlm-release-gate"

REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "unconstrained_json_validity_rate",
    "field_f1",
    "mean_teds_full",
    "mean_teds_struct",
    "accounting_verified_rate",
    "ttft_p95_c32_ms",
    "throughput_c32_tok_s",
    "serving_failed_requests",
    "cross_ticker_leakage_total",
    "loadtest_failed_rate_max",
)


@dataclass(frozen=True, slots=True)
class GateConfig:
    """Version-controlled promotion rules loaded from `configs/eval_gate_thresholds.yaml`."""

    model_registry_name: str
    target_model_variant: str
    candidate_alias: str
    production_alias: str
    required_mode: str
    required_dvc_data_hash: str
    required_sample_size_min: int
    required_image_dpi: int
    required_vlm_min_pixels: int
    required_vlm_max_pixels: int
    min_unconstrained_json_validity: float
    min_field_f1: float
    min_teds_full: float
    min_teds_struct: float
    min_accounting_verified_rate: float
    max_ttft_p95_c32_ms: float
    min_throughput_c32_tok_s: float
    max_serving_failed_requests: int
    max_cross_ticker_leakage: int
    max_loadtest_failed_rate: float


@dataclass(frozen=True, slots=True)
class CandidateSnapshot:
    """Normalized provenance and evaluation metrics for a single release candidate."""

    source: Literal["reports", "mlflow"]
    model_variant: str
    mode: str
    dvc_data_hash: str
    sample_size: int
    image_dpi: int
    vlm_min_pixels: int
    vlm_max_pixels: int
    git_commit: str
    metrics: dict[str, Any]
    run_id: str | None = None
    model_version: str | None = None
    auxiliary_modes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GateCheckDetail:
    """Result of a single provenance or threshold check."""

    name: str
    passed: bool
    actual: Any
    expected: str
    reason: str = ""


@dataclass(frozen=True, slots=True)
class GateEvaluationResult:
    """Full audit result emitted by the Eval Gate."""

    passed: bool
    source: str
    target_model_variant: str
    candidate_model_variant: str
    run_id: str | None
    model_version: str | None
    checks: list[GateCheckDetail] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    promoted_alias: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "source": self.source,
            "target_model_variant": self.target_model_variant,
            "candidate_model_variant": self.candidate_model_variant,
            "run_id": self.run_id,
            "model_version": self.model_version,
            "promoted_alias": self.promoted_alias,
            "failures": list(self.failures),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "actual": c.actual,
                    "expected": c.expected,
                    "reason": c.reason,
                }
                for c in self.checks
            ],
        }


def _parse_finite_float(raw: Any, field_name: str) -> float:
    """Parse a finite numeric float, strictly rejecting None, bool, NaN, and Inf."""
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Metric '{field_name}' is missing or invalid (got {raw!r}).")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric '{field_name}' is non-numeric (got {raw!r}).") from exc
    if not math.isfinite(val):
        raise ValueError(f"Metric '{field_name}' is NaN/Inf (got {raw!r}).")
    return val


def load_gate_config(path: Path = DEFAULT_THRESHOLDS_PATH) -> GateConfig:
    """Load and validate locked promotion thresholds from YAML."""
    if not path.is_file():
        raise FileNotFoundError(f"Eval gate thresholds config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid YAML root in {path}; expected mapping.")

    locks = raw.get("provenance_locks") or {}
    th = raw.get("thresholds") or {}
    target_variant = str(raw.get("target_model_variant") or "").strip()
    if not target_variant:
        raise ValueError("configs/eval_gate_thresholds.yaml MUST define `target_model_variant`.")

    cfg = GateConfig(
        model_registry_name=str(raw.get("model_registry_name") or "").strip(),
        target_model_variant=target_variant,
        candidate_alias=str(raw.get("candidate_alias") or "Staging").strip(),
        production_alias=str(raw.get("production_alias") or "Production").strip(),
        required_mode=str(locks.get("required_mode") or "full").strip().lower(),
        required_dvc_data_hash=str(locks.get("required_dvc_data_hash") or "").strip(),
        required_sample_size_min=int(locks.get("required_sample_size_min", 200)),
        required_image_dpi=int(locks.get("required_image_dpi", 150)),
        required_vlm_min_pixels=int(locks.get("required_vlm_min_pixels", 200704)),
        required_vlm_max_pixels=int(locks.get("required_vlm_max_pixels", 1003520)),
        min_unconstrained_json_validity=_parse_finite_float(
            th.get("min_unconstrained_json_validity"), "min_unconstrained_json_validity"
        ),
        min_field_f1=_parse_finite_float(th.get("min_field_f1"), "min_field_f1"),
        min_teds_full=_parse_finite_float(th.get("min_teds_full"), "min_teds_full"),
        min_teds_struct=_parse_finite_float(th.get("min_teds_struct"), "min_teds_struct"),
        min_accounting_verified_rate=_parse_finite_float(
            th.get("min_accounting_verified_rate"), "min_accounting_verified_rate"
        ),
        max_ttft_p95_c32_ms=_parse_finite_float(
            th.get("max_ttft_p95_c32_ms"), "max_ttft_p95_c32_ms"
        ),
        min_throughput_c32_tok_s=_parse_finite_float(
            th.get("min_throughput_c32_tok_s"), "min_throughput_c32_tok_s"
        ),
        max_serving_failed_requests=int(th.get("max_serving_failed_requests", 0)),
        max_cross_ticker_leakage=int(th.get("max_cross_ticker_leakage", 0)),
        max_loadtest_failed_rate=_parse_finite_float(
            th.get("max_loadtest_failed_rate"), "max_loadtest_failed_rate"
        ),
    )
    if cfg.required_mode != "full":
        raise ValueError("Eval gate config MUST enforce required_mode == 'full'.")
    if not cfg.model_registry_name or not cfg.required_dvc_data_hash:
        raise ValueError(
            "Eval gate config MUST specify non-empty model_registry_name "
            "and required_dvc_data_hash."
        )
    return cfg


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark report not found: {path}")
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def load_candidate_from_reports(
    *,
    target_model_variant: str,
    table1_path: Path = DEFAULT_TABLE1_PATH,
    table2_path: Path = DEFAULT_TABLE2_PATH,
    loadtest_path: Path = DEFAULT_LOADTEST_PATH,
) -> CandidateSnapshot:
    """Extract flagship candidate provenance & metrics from committed `reports/full/*.json`."""
    t1 = _read_json_file(table1_path)
    t2 = _read_json_file(table2_path)
    t4 = _read_json_file(loadtest_path)

    p1 = t1.get("provenance") or {}
    p2 = t2.get("provenance") or {}
    p4 = t4.get("provenance") or {}

    variants = (t1.get("metrics") or {}).get("variants") or {}
    matched_variants = [
        (label, entry)
        for label, entry in variants.items()
        if isinstance(entry, dict) and str(entry.get("model") or "").strip() == target_model_variant
    ]
    if len(matched_variants) != 1:
        available = [
            str(e.get("model"))
            for e in variants.values()
            if isinstance(e, dict) and e.get("model") is not None
        ]
        raise KeyError(
            f"Expected exactly 1 variant matching target_model_variant='{target_model_variant}' "
            f"in {table1_path}, found {len(matched_variants)} (available={available})."
        )
    _, flagship = matched_variants[0]
    styles = flagship.get("styles") or {}
    unc_metrics = (styles.get("unconstrained") or {}).get("metrics") or {}
    con_metrics = (styles.get("constrained") or {}).get("metrics") or {}

    t2_metrics = t2.get("metrics") or {}
    t2_model = str(t2_metrics.get("model") or "").strip()
    if t2_model != target_model_variant:
        raise ValueError(
            f"Table 2 serving report model '{t2_model}' does not match locked "
            f"target_model_variant '{target_model_variant}'."
        )
    levels = t2_metrics.get("levels") or []
    c32_rows = [lvl for lvl in levels if isinstance(lvl, dict) and lvl.get("concurrency") == 32]
    if len(c32_rows) != 1:
        raise KeyError(f"Expected concurrency=32 benchmark level in {table2_path}.")
    c32 = c32_rows[0]

    t4_metrics = t4.get("metrics") or {}
    cache_off = t4_metrics.get("cache_off") or {}
    cache_on = t4_metrics.get("cache_on") or {}
    off_fail = cache_off.get("failed_rate")
    on_fail = cache_on.get("failed_rate")
    max_fail_rate: Any
    if off_fail is None or on_fail is None:
        max_fail_rate = None
    else:
        max_fail_rate = max(
            _parse_finite_float(off_fail, "cache_off.failed_rate"),
            _parse_finite_float(on_fail, "cache_on.failed_rate"),
        )

    metrics: dict[str, Any] = {
        "unconstrained_json_validity_rate": unc_metrics.get("unconstrained_json_validity_rate"),
        "field_f1": con_metrics.get("field_f1"),
        "mean_teds_full": con_metrics.get("mean_teds_full"),
        "mean_teds_struct": con_metrics.get("mean_teds_struct"),
        "accounting_verified_rate": con_metrics.get("accounting_verified_rate"),
        "ttft_p95_c32_ms": c32.get("ttft_p95_ms"),
        "throughput_c32_tok_s": c32.get("throughput_tok_s"),
        "serving_failed_requests": c32.get("requests_failed"),
        "cross_ticker_leakage_total": t4_metrics.get("cross_ticker_leakage_total"),
        "loadtest_failed_rate_max": max_fail_rate,
    }

    aux_modes = (
        str(p2.get("mode") or "").strip().lower(),
        str(p4.get("mode") or "").strip().lower(),
    )
    return CandidateSnapshot(
        source="reports",
        model_variant=str(flagship.get("model") or "").strip(),
        mode=str(p1.get("mode") or "").strip().lower(),
        dvc_data_hash=str(p1.get("dvc_data_hash") or "").strip(),
        sample_size=int(p1.get("sample_size") or 0),
        image_dpi=int(p1.get("image_dpi") or 0),
        vlm_min_pixels=int(p1.get("vlm_min_pixels") or 0),
        vlm_max_pixels=int(p1.get("vlm_max_pixels") or 0),
        git_commit=str(p1.get("git_commit") or "unknown").strip(),
        metrics=metrics,
        auxiliary_modes=aux_modes,
    )


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve MLflow tracking URI, defaulting to local `file:./mlruns` (ADR/004)."""
    if tracking_uri and tracking_uri.strip():
        return tracking_uri.strip()
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri and "<username>" not in env_uri:
        return env_uri
    return Path("mlruns").resolve().as_uri()


def sync_reports_to_mlflow(
    *,
    config: GateConfig,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    table1_path: Path = DEFAULT_TABLE1_PATH,
    table2_path: Path = DEFAULT_TABLE2_PATH,
    loadtest_path: Path = DEFAULT_LOADTEST_PATH,
) -> tuple[str, str]:
    """Log verified `reports/full/*.json` candidate into MLflow and register `@Staging` alias."""
    snapshot = load_candidate_from_reports(
        target_model_variant=config.target_model_variant,
        table1_path=table1_path,
        table2_path=table2_path,
        loadtest_path=loadtest_path,
    )
    resolved_uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=resolved_uri)

    with mlflow.start_run(run_name=f"candidate-{config.model_registry_name}") as run:
        run_id = str(run.info.run_id)
        mlflow.log_params(
            {
                "mode": snapshot.mode,
                "table2_mode": snapshot.auxiliary_modes[0] if snapshot.auxiliary_modes else "",
                "loadtest_mode": (
                    snapshot.auxiliary_modes[1] if len(snapshot.auxiliary_modes) > 1 else ""
                ),
                "target_model_variant": snapshot.model_variant,
                "dvc_data_hash": snapshot.dvc_data_hash,
                "git_commit": snapshot.git_commit,
                "sample_size": str(snapshot.sample_size),
                "image_dpi": str(snapshot.image_dpi),
                "vlm_min_pixels": str(snapshot.vlm_min_pixels),
                "vlm_max_pixels": str(snapshot.vlm_max_pixels),
            }
        )
        mlflow.set_tags(
            {
                "mode": snapshot.mode,
                "target_model_variant": snapshot.model_variant,
                "dvc_data_hash": snapshot.dvc_data_hash,
                "eval_gate_source": "reports_sync",
            }
        )
        numeric_metrics: dict[str, float] = {}
        for k in REQUIRED_METRIC_KEYS:
            numeric_metrics[k] = _parse_finite_float(snapshot.metrics.get(k), k)
        mlflow.log_metrics(numeric_metrics)
        mlflow.log_artifact(str(table1_path), artifact_path="reports")
        mlflow.log_artifact(str(table2_path), artifact_path="reports")
        mlflow.log_artifact(str(loadtest_path), artifact_path="reports")
        artifact_uri = f"{run.info.artifact_uri}/reports"

    try:
        client.get_registered_model(config.model_registry_name)
    except Exception:  # noqa: BLE001
        client.create_registered_model(
            name=config.model_registry_name,
            description=(
                f"FinDoc-VLM flagship VLM ({config.target_model_variant}) "
                "governed by automated Eval Gate (ADR/004)."
            ),
        )
    mv = client.create_model_version(
        name=config.model_registry_name,
        source=artifact_uri,
        run_id=run_id,
        description=f"Synced from reports/full/* (commit={snapshot.git_commit})",
    )
    version = str(mv.version)
    client.set_registered_model_alias(
        name=config.model_registry_name,
        alias=config.candidate_alias,
        version=version,
    )
    return run_id, version


def load_candidate_from_mlflow(
    *,
    config: GateConfig,
    tracking_uri: str | None = None,
    run_id: str | None = None,
) -> CandidateSnapshot:
    """Load candidate run & metrics from MLflow Tracking Store / Model Registry `@Staging`."""
    resolved_uri = resolve_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=resolved_uri)

    model_version: str | None = None
    target_run_id = (run_id or "").strip()
    if not target_run_id:
        mv = client.get_model_version_by_alias(
            name=config.model_registry_name, alias=config.candidate_alias
        )
        model_version = str(mv.version)
        target_run_id = str(mv.run_id or "").strip()
        if not target_run_id:
            raise RuntimeError(
                f"Model '{config.model_registry_name}@{config.candidate_alias}' "
                f"(version {model_version}) has no backing MLflow run_id."
            )

    run = client.get_run(target_run_id)
    params = run.data.params
    tags = run.data.tags
    raw_metrics: dict[str, Any] = dict(run.data.metrics)

    mode = str(params.get("mode") or tags.get("mode") or "").strip().lower()
    variant = str(
        params.get("target_model_variant") or tags.get("target_model_variant") or ""
    ).strip()
    dvc_hash = str(params.get("dvc_data_hash") or tags.get("dvc_data_hash") or "").strip()
    git_commit = str(params.get("git_commit") or tags.get("git_commit") or "unknown").strip()

    aux_modes: list[str] = []
    for key in ("table2_mode", "loadtest_mode"):
        val = str(params.get(key) or tags.get(key) or "").strip().lower()
        if val:
            aux_modes.append(val)

    return CandidateSnapshot(
        source="mlflow",
        model_variant=variant,
        mode=mode,
        dvc_data_hash=dvc_hash,
        sample_size=int(params.get("sample_size") or 0),
        image_dpi=int(params.get("image_dpi") or 0),
        vlm_min_pixels=int(params.get("vlm_min_pixels") or 0),
        vlm_max_pixels=int(params.get("vlm_max_pixels") or 0),
        git_commit=git_commit,
        metrics=raw_metrics,
        run_id=target_run_id,
        model_version=model_version,
        auxiliary_modes=tuple(aux_modes),
    )


def evaluate_candidate(snapshot: CandidateSnapshot, config: GateConfig) -> GateEvaluationResult:
    """Strictly validate provenance locks, NaN/None guards, and all promotion thresholds."""
    checks: list[GateCheckDetail] = []
    failures: list[str] = []

    def _record(name: str, passed: bool, actual: Any, expected: str, reason: str = "") -> None:
        checks.append(
            GateCheckDetail(
                name=name, passed=passed, actual=actual, expected=expected, reason=reason
            )
        )
        if not passed:
            detail = f"{name}: actual={actual!r}, expected={expected}"
            if reason:
                detail += f" ({reason})"
            failures.append(detail)

    # 1. Hard Provenance & Variant Locks
    _record(
        "target_model_variant",
        snapshot.model_variant == config.target_model_variant,
        snapshot.model_variant,
        f"== {config.target_model_variant}",
    )
    all_modes_full = snapshot.mode == config.required_mode and all(
        m == config.required_mode for m in snapshot.auxiliary_modes
    )
    mode_actual = (
        snapshot.mode
        if not snapshot.auxiliary_modes
        else f"{snapshot.mode} (aux={list(snapshot.auxiliary_modes)})"
    )
    _record(
        "provenance.mode",
        all_modes_full,
        mode_actual,
        f"== {config.required_mode!r} (smoke runs strictly forbidden)",
    )
    _record(
        "provenance.dvc_data_hash",
        snapshot.dvc_data_hash == config.required_dvc_data_hash,
        snapshot.dvc_data_hash,
        f"== {config.required_dvc_data_hash}",
    )
    _record(
        "provenance.sample_size",
        snapshot.sample_size >= config.required_sample_size_min,
        snapshot.sample_size,
        f">= {config.required_sample_size_min}",
    )
    _record(
        "provenance.image_dpi",
        snapshot.image_dpi == config.required_image_dpi,
        snapshot.image_dpi,
        f"== {config.required_image_dpi}",
    )
    _record(
        "provenance.vlm_min_pixels",
        snapshot.vlm_min_pixels == config.required_vlm_min_pixels,
        snapshot.vlm_min_pixels,
        f"== {config.required_vlm_min_pixels}",
    )
    _record(
        "provenance.vlm_max_pixels",
        snapshot.vlm_max_pixels == config.required_vlm_max_pixels,
        snapshot.vlm_max_pixels,
        f"== {config.required_vlm_max_pixels}",
    )

    # 2. Strict Numeric / NaN Guard + Metric Threshold Rules
    metric_rules: list[tuple[str, Literal[">=", "<="], float]] = [
        ("unconstrained_json_validity_rate", ">=", config.min_unconstrained_json_validity),
        ("field_f1", ">=", config.min_field_f1),
        ("mean_teds_full", ">=", config.min_teds_full),
        ("mean_teds_struct", ">=", config.min_teds_struct),
        ("accounting_verified_rate", ">=", config.min_accounting_verified_rate),
        ("ttft_p95_c32_ms", "<=", config.max_ttft_p95_c32_ms),
        ("throughput_c32_tok_s", ">=", config.min_throughput_c32_tok_s),
        ("serving_failed_requests", "<=", float(config.max_serving_failed_requests)),
        ("cross_ticker_leakage_total", "<=", float(config.max_cross_ticker_leakage)),
        ("loadtest_failed_rate_max", "<=", config.max_loadtest_failed_rate),
    ]

    for key, op, limit in metric_rules:
        raw_val = snapshot.metrics.get(key)
        try:
            val = _parse_finite_float(raw_val, key)
        except ValueError as exc:
            _record(key, False, raw_val, f"{op} {limit}", reason=str(exc))
            continue

        ok = (val >= limit) if op == ">=" else (val <= limit)
        _record(key, ok, val, f"{op} {limit}")

    return GateEvaluationResult(
        passed=len(failures) == 0,
        source=snapshot.source,
        target_model_variant=config.target_model_variant,
        candidate_model_variant=snapshot.model_variant,
        run_id=snapshot.run_id,
        model_version=snapshot.model_version,
        checks=checks,
        failures=failures,
    )


def promote_mlflow_model(
    *,
    config: GateConfig,
    tracking_uri: str | None,
    run_id: str | None,
    model_version: str | None,
) -> str:
    """Promote validated candidate model version to `@Production` alias in MLflow Registry."""
    resolved_uri = resolve_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    target_version = model_version
    if not target_version:
        mv = client.get_model_version_by_alias(
            name=config.model_registry_name, alias=config.candidate_alias
        )
        target_version = str(mv.version)

    client.set_registered_model_alias(
        name=config.model_registry_name,
        alias=config.production_alias,
        version=target_version,
    )
    if run_id:
        client.set_tag(run_id, "eval_gate_status", "PASSED")
        client.set_tag(run_id, "promoted_alias", config.production_alias)
    return f"{config.model_registry_name}@{config.production_alias} -> v{target_version}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FinDoc-VLM Automated CI/CD Eval Gate & MLflow Registry Promoter (ADR/004)."
    )
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS_PATH)
    parser.add_argument(
        "--source",
        choices=("reports", "mlflow"),
        default="reports",
        help="Evaluation source: git-tracked `reports/full/*.json` (CI) or MLflow store.",
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--table1", type=Path, default=DEFAULT_TABLE1_PATH)
    parser.add_argument("--table2", type=Path, default=DEFAULT_TABLE2_PATH)
    parser.add_argument("--loadtest", type=Path, default=DEFAULT_LOADTEST_PATH)
    parser.add_argument(
        "--sync-from-reports",
        action="store_true",
        help="Sync committed `reports/full/*.json` into MLflow as `@Staging` before evaluating.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate all provenance & metric gates without promoting MLflow `@Production` alias.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_gate_config(args.thresholds)
    synced_info: dict[str, str] | None = None
    if args.sync_from_reports:
        sync_run_id, sync_version = sync_reports_to_mlflow(
            config=config,
            tracking_uri=args.tracking_uri,
            table1_path=args.table1,
            table2_path=args.table2,
            loadtest_path=args.loadtest,
        )
        synced_info = {
            "run_id": sync_run_id,
            "model_version": sync_version,
            "alias": config.candidate_alias,
        }

    if args.source == "mlflow":
        snapshot = load_candidate_from_mlflow(
            config=config,
            tracking_uri=args.tracking_uri,
            run_id=args.run_id,
        )
    else:
        snapshot = load_candidate_from_reports(
            target_model_variant=config.target_model_variant,
            table1_path=args.table1,
            table2_path=args.table2,
            loadtest_path=args.loadtest,
        )

    result = evaluate_candidate(snapshot, config)
    promoted_alias: str | None = None
    if result.passed and args.source == "mlflow" and not args.dry_run:
        promoted_alias = promote_mlflow_model(
            config=config,
            tracking_uri=args.tracking_uri,
            run_id=result.run_id,
            model_version=result.model_version,
        )
        result = GateEvaluationResult(
            passed=result.passed,
            source=result.source,
            target_model_variant=result.target_model_variant,
            candidate_model_variant=result.candidate_model_variant,
            run_id=result.run_id,
            model_version=result.model_version,
            checks=result.checks,
            failures=result.failures,
            promoted_alias=promoted_alias,
        )

    output = result.to_dict()
    output["dry_run"] = bool(args.dry_run)
    if synced_info is not None:
        output["synced_staging"] = synced_info

    payload = json.dumps(output, indent=2, ensure_ascii=False)
    print(payload)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")

    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
