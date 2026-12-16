"""Unit & integration tests for Automated CI/CD Eval Gate (`src/eval/mlflow_gate.py`)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.eval.mlflow_gate import (
    DEFAULT_LOADTEST_PATH,
    DEFAULT_TABLE1_PATH,
    DEFAULT_TABLE2_PATH,
    DEFAULT_THRESHOLDS_PATH,
    evaluate_candidate,
    load_candidate_from_mlflow,
    load_candidate_from_reports,
    load_gate_config,
    main,
    promote_mlflow_model,
    sync_reports_to_mlflow,
)


def _copy_reports(tmp_path: Path) -> tuple[Path, Path, Path]:
    t1 = tmp_path / "phase3_table1_extraction.json"
    t2 = tmp_path / "phase3_table2_vllm_serving.json"
    t4 = tmp_path / "phase4_loadtest.json"
    t1.write_text(DEFAULT_TABLE1_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    t2.write_text(DEFAULT_TABLE2_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    t4.write_text(DEFAULT_LOADTEST_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return t1, t2, t4


def test_real_committed_reports_pass_eval_gate() -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    snap = load_candidate_from_reports(
        target_model_variant=cfg.target_model_variant,
        table1_path=DEFAULT_TABLE1_PATH,
        table2_path=DEFAULT_TABLE2_PATH,
        loadtest_path=DEFAULT_LOADTEST_PATH,
    )
    res = evaluate_candidate(snap, cfg)
    assert res.passed is True, f"Real full reports unexpectedly failed gate: {res.failures}"
    assert res.candidate_model_variant == "Heikapu/findoc-qwen2.5-vl-7b-sft-dpo-awq"
    assert len(res.failures) == 0


def test_gate_rejects_smoke_mode_in_reports(tmp_path: Path) -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    t1, t2, t4 = _copy_reports(tmp_path)
    data = json.loads(t1.read_text(encoding="utf-8"))
    data["provenance"]["mode"] = "smoke"
    t1.write_text(json.dumps(data), encoding="utf-8")

    snap = load_candidate_from_reports(
        target_model_variant=cfg.target_model_variant,
        table1_path=t1,
        table2_path=t2,
        loadtest_path=t4,
    )
    res = evaluate_candidate(snap, cfg)
    assert res.passed is False
    assert any("provenance.mode" in f for f in res.failures)


def test_gate_rejects_auxiliary_table2_smoke_mode(tmp_path: Path) -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    t1, t2, t4 = _copy_reports(tmp_path)
    data2 = json.loads(t2.read_text(encoding="utf-8"))
    data2["provenance"]["mode"] = "smoke"
    t2.write_text(json.dumps(data2), encoding="utf-8")

    snap = load_candidate_from_reports(
        target_model_variant=cfg.target_model_variant,
        table1_path=t1,
        table2_path=t2,
        loadtest_path=t4,
    )
    res = evaluate_candidate(snap, cfg)
    assert res.passed is False
    assert any("provenance.mode" in f for f in res.failures)


def test_gate_fails_fast_when_target_variant_missing(tmp_path: Path) -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    t1, t2, t4 = _copy_reports(tmp_path)
    data = json.loads(t1.read_text(encoding="utf-8"))
    variants = copy.deepcopy(data["metrics"]["variants"])
    variants = {k: v for k, v in variants.items() if v.get("model") != cfg.target_model_variant}
    data["metrics"]["variants"] = variants
    t1.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(KeyError, match=cfg.target_model_variant):
        load_candidate_from_reports(
            target_model_variant=cfg.target_model_variant,
            table1_path=t1,
            table2_path=t2,
            loadtest_path=t4,
        )


@pytest.mark.parametrize(
    ("metric_key", "bad_value"),
    [
        ("field_f1", None),
        ("field_f1", float("nan")),
        ("mean_teds_full", float("inf")),
        ("unconstrained_json_validity_rate", True),
        ("field_f1", 0.45),
        ("mean_teds_full", 0.70),
        ("accounting_verified_rate", 0.30),
        ("ttft_p95_c32_ms", 2500.0),
        ("throughput_c32_tok_s", 200.0),
        ("serving_failed_requests", 1),
        ("cross_ticker_leakage_total", 1),
        ("loadtest_failed_rate_max", 0.05),
    ],
)
def test_gate_blocks_nan_missing_and_below_threshold_metrics(
    metric_key: str, bad_value: Any
) -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    snap = load_candidate_from_reports(target_model_variant=cfg.target_model_variant)
    mutated_metrics = dict(snap.metrics)
    mutated_metrics[metric_key] = bad_value
    mutated = type(snap)(
        source=snap.source,
        model_variant=snap.model_variant,
        mode=snap.mode,
        dvc_data_hash=snap.dvc_data_hash,
        sample_size=snap.sample_size,
        image_dpi=snap.image_dpi,
        vlm_min_pixels=snap.vlm_min_pixels,
        vlm_max_pixels=snap.vlm_max_pixels,
        git_commit=snap.git_commit,
        metrics=mutated_metrics,
        auxiliary_modes=snap.auxiliary_modes,
    )
    res = evaluate_candidate(mutated, cfg)
    assert res.passed is False
    assert any(metric_key in f for f in res.failures)


def test_gate_blocks_wrong_dvc_hash_or_pixel_parity() -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    snap = load_candidate_from_reports(target_model_variant=cfg.target_model_variant)
    bad = type(snap)(
        source=snap.source,
        model_variant=snap.model_variant,
        mode=snap.mode,
        dvc_data_hash="0000000000000000",
        sample_size=snap.sample_size,
        image_dpi=300,
        vlm_min_pixels=snap.vlm_min_pixels,
        vlm_max_pixels=2_000_000,
        git_commit=snap.git_commit,
        metrics=snap.metrics,
        auxiliary_modes=snap.auxiliary_modes,
    )
    res = evaluate_candidate(bad, cfg)
    assert res.passed is False
    assert any("provenance.dvc_data_hash" in f for f in res.failures)
    assert any("provenance.image_dpi" in f for f in res.failures)
    assert any("provenance.vlm_max_pixels" in f for f in res.failures)


def test_mlflow_sync_dry_run_and_live_alias_promotion(tmp_path: Path) -> None:
    cfg = load_gate_config(DEFAULT_THRESHOLDS_PATH)
    tracking_uri = (tmp_path / "mlruns").as_uri()
    run_id, version = sync_reports_to_mlflow(
        config=cfg,
        tracking_uri=tracking_uri,
        table1_path=DEFAULT_TABLE1_PATH,
        table2_path=DEFAULT_TABLE2_PATH,
        loadtest_path=DEFAULT_LOADTEST_PATH,
    )
    assert run_id
    assert version == "1"

    # Dry-run via CLI must pass and MUST NOT create Production alias yet
    rc_dry = main(["--source", "mlflow", "--tracking-uri", tracking_uri, "--dry-run"])
    assert rc_dry == 0
    client = MlflowClient(tracking_uri=tracking_uri)
    with pytest.raises(Exception):  # noqa: B017
        client.get_model_version_by_alias(cfg.model_registry_name, cfg.production_alias)

    # Full run via CLI promotes Staging -> Production alias
    rc_live = main(["--source", "mlflow", "--tracking-uri", tracking_uri])
    assert rc_live == 0
    prod_mv = client.get_model_version_by_alias(cfg.model_registry_name, cfg.production_alias)
    assert str(prod_mv.version) == version
    assert prod_mv.run_id == run_id

    # Verify smoke run logged directly into MLflow is strictly rejected
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("smoke-test-exp")
    with mlflow.start_run(run_name="bad-smoke-run") as smoke_run:
        mlflow.log_params(
            {
                "mode": "smoke",
                "target_model_variant": cfg.target_model_variant,
                "dvc_data_hash": cfg.required_dvc_data_hash,
                "sample_size": "50",
                "image_dpi": "150",
                "vlm_min_pixels": "200704",
                "vlm_max_pixels": "1003520",
            }
        )
        mlflow.log_metrics(
            {
                "unconstrained_json_validity_rate": 0.99,
                "field_f1": 0.95,
                "mean_teds_full": 0.98,
                "mean_teds_struct": 0.99,
                "accounting_verified_rate": 1.0,
                "ttft_p95_c32_ms": 500.0,
                "throughput_c32_tok_s": 800.0,
                "serving_failed_requests": 0.0,
                "cross_ticker_leakage_total": 0.0,
                "loadtest_failed_rate_max": 0.0,
            }
        )
        smoke_run_id = str(smoke_run.info.run_id)

    smoke_snap = load_candidate_from_mlflow(
        config=cfg, tracking_uri=tracking_uri, run_id=smoke_run_id
    )
    smoke_res = evaluate_candidate(smoke_snap, cfg)
    assert smoke_res.passed is False
    assert any("provenance.mode" in f for f in smoke_res.failures)
    assert math.isfinite(smoke_snap.metrics["field_f1"])

    # Direct promotion helper returns clean summary string
    promoted = promote_mlflow_model(
        config=cfg, tracking_uri=tracking_uri, run_id=run_id, model_version=version
    )
    assert "@Production -> v1" in promoted
