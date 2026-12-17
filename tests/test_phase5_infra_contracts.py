"""Static & contract tests for Phase 5 infrastructure, Modal security, Terraform & Demo UI."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.seed_demo_cloud import (
    MAX_DEMO_PAGES,
    select_curated_vn30_pages,
    validate_demo_page_limit,
    verify_redis_cloud_redisearch,
)
from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS
from src.gateway.config import GatewaySettings

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_modal_stub() -> types.ModuleType:
    """Minimal in-memory Modal 1.x stub so tests can verify Modal helper functions offline."""
    stub = types.ModuleType("modal")

    class _DummyImage:
        @classmethod
        def from_registry(cls, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return cls()

        @classmethod
        def debian_slim(cls, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return cls()

        def entrypoint(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

        def env(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

        def pip_install(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

        def uv_pip_install(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

        def run_function(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

        def add_local_dir(self, *_args: Any, **_kwargs: Any) -> _DummyImage:
            return self

    class _DummyApp:
        def __init__(self, _name: str) -> None:
            self.name = _name

        def function(self, *_args: Any, **_kwargs: Any) -> Any:
            return lambda fn: fn

    class _DummyNamed:
        @classmethod
        def from_name(cls, *_args: Any, **_kwargs: Any) -> _DummyNamed:
            return cls()

    stub.App = _DummyApp  # type: ignore[attr-defined]
    stub.Image = _DummyImage  # type: ignore[attr-defined]
    stub.Secret = _DummyNamed  # type: ignore[attr-defined]
    stub.Volume = _DummyNamed  # type: ignore[attr-defined]
    stub.concurrent = lambda *_a, **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
    stub.web_server = lambda *_a, **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
    stub.asgi_app = lambda *_a, **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
    return stub


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pixel_parity_locked_across_vllm_dockerfile_helm_and_modal() -> None:
    dockerfile_vllm = (REPO_ROOT / "docker/Dockerfile.vllm").read_text(encoding="utf-8")
    assert str(IMAGE_DPI) in dockerfile_vllm
    assert str(VLM_MIN_PIXELS) in dockerfile_vllm
    assert str(VLM_MAX_PIXELS) in dockerfile_vllm
    assert "--mm-processor-kwargs" in dockerfile_vllm
    assert "--limit-mm-per-prompt" in dockerfile_vllm
    # Production Dockerfile.vllm MUST NOT force --enforce-eager (reserved for Modal cold start)
    assert "--enforce-eager" not in dockerfile_vllm

    values_gpu = yaml.safe_load(
        (REPO_ROOT / "infra/helm/findoc-vlm/values-gpu.yaml").read_text(encoding="utf-8")
    )
    assert values_gpu["vllm"]["enabled"] is True
    assert values_gpu["vllm"]["minPixels"] == VLM_MIN_PIXELS
    assert values_gpu["vllm"]["maxPixels"] == VLM_MAX_PIXELS
    assert values_gpu["vllm"]["resources"]["limits"]["nvidia.com/gpu"] == "1"

    modal_vllm = (REPO_ROOT / "infra/modal/vllm_app.py").read_text(encoding="utf-8")
    assert str(VLM_MIN_PIXELS) in modal_vllm or "200_704" in modal_vllm
    assert str(VLM_MAX_PIXELS) in modal_vllm or "1_003_520" in modal_vllm
    assert "--api-key" in modal_vllm
    assert "--enforce-eager" in modal_vllm
    assert ".entrypoint([])" in modal_vllm
    assert "scaledown_window=120" in modal_vllm
    assert "max_containers=1" in modal_vllm


def test_modal_vllm_and_gateway_runtime_security_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "modal", _make_modal_stub())

    vllm_mod = _load_module_from_path("test_modal_vllm_app", REPO_ROOT / "infra/modal/vllm_app.py")
    with pytest.raises(RuntimeError, match="VLLM_API_KEY"):
        vllm_mod.build_vllm_serve_command(api_key="")
    with pytest.raises(RuntimeError, match="VLLM_API_KEY"):
        vllm_mod.build_vllm_serve_command(api_key="not-needed")

    cmd = vllm_mod.build_vllm_serve_command(api_key="sk-findoc-prod-secret")
    assert "--api-key" in cmd
    assert cmd[cmd.index("--api-key") + 1] == "sk-findoc-prod-secret"
    assert "--enforce-eager" in cmd
    mm_args = json.loads(cmd[cmd.index("--mm-processor-kwargs") + 1])
    assert mm_args == {"min_pixels": VLM_MIN_PIXELS, "max_pixels": VLM_MAX_PIXELS}

    gw_mod = _load_module_from_path(
        "test_modal_gateway_app", REPO_ROOT / "infra/modal/gateway_app.py"
    )
    monkeypatch.setenv("REDIS_URL", "redis://default:pw@redis.cloud:12345/0")
    monkeypatch.delenv("CELERY_BROKER_URL", raising=False)
    monkeypatch.delenv("DEMO_ADMIN_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEMO_ADMIN_KEY"):
        gw_mod.configure_demo_environment()

    monkeypatch.setenv("DEMO_ADMIN_KEY", "admin-secret-xyz")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("CELERY_BROKER_URL", raising=False)
    monkeypatch.setenv("QDRANT_CLOUD_URL", "https://cluster.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_CLOUD_API_KEY", "qdrant-secret")
    monkeypatch.setenv("REDIS_CLOUD_URL", "redis://default:pw@redis.cloud:12345/0")
    gw_mod.configure_demo_environment()
    import os

    assert os.environ["DEMO_MODE"] == "true"
    assert os.environ["QDRANT_URL"] == "https://cluster.qdrant.io:6333"
    assert os.environ["QDRANT_API_KEY"] == "qdrant-secret"
    assert os.environ["REDIS_URL"] == "redis://default:pw@redis.cloud:12345/0"
    assert os.environ["CELERY_BROKER_URL"] == "redis://default:pw@redis.cloud:12345/0"


def test_helm_templates_prevent_k8s_service_link_port_collision_and_protect_celery() -> None:
    templates_dir = REPO_ROOT / "infra/helm/findoc-vlm/templates"
    for fname in (
        "gateway-deployment.yaml",
        "worker-deployment.yaml",
        "qdrant-statefulset.yaml",
        "redis-deployment.yaml",
        "vllm-deployment.yaml",
    ):
        txt = (templates_dir / fname).read_text(encoding="utf-8")
        assert "enableServiceLinks: false" in txt, f"{fname} missing enableServiceLinks: false"

    values_cpu = yaml.safe_load(
        (REPO_ROOT / "infra/helm/findoc-vlm/values.yaml").read_text(encoding="utf-8")
    )
    assert values_cpu["vllm"]["enabled"] is False
    assert values_cpu["qdrant"]["onDiskPayload"] is True
    assert values_cpu["redis"]["maxMemoryPolicy"] == "volatile-lru"


def test_terraform_scope_lock_forbids_paid_k8s_or_gpu_clusters() -> None:
    tf_dir = REPO_ROOT / "infra/terraform"
    tf_files = sorted(tf_dir.glob("*.tf"))
    assert len(tf_files) >= 4
    combined = "\n".join(p.read_text(encoding="utf-8").lower() for p in tf_files)
    forbidden = (
        "google_container_cluster",
        "google_container_node_pool",
        "aws_eks_cluster",
        "aws_eks_node_group",
        "azurerm_kubernetes_cluster",
        "nvidia",
        "g2-standard",
        "g5.xlarge",
    )
    for token in forbidden:
        assert token not in combined, f"Scope-lock violation in infra/terraform: found '{token}'"
    assert "aws_s3_bucket" in combined
    assert "aws_s3_bucket_public_access_block" in combined
    assert "aws_iam_policy" in combined


def test_modal_and_demo_ui_python_syntax_and_guardrails() -> None:
    for rel in ("infra/modal/vllm_app.py", "infra/modal/gateway_app.py", "demo_ui/app.py"):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src_text)

    gw_modal = (REPO_ROOT / "infra/modal/gateway_app.py").read_text(encoding="utf-8")
    assert '"DEMO_MODE": "true"' in gw_modal
    assert '"DEMO_RATE_LIMIT_RPM": "10"' in gw_modal
    assert "CELERY_BROKER_URL" in gw_modal

    ui_text = (REPO_ROOT / "demo_ui/app.py").read_text(encoding="utf-8")
    assert "HTTP_TIMEOUT_SECONDS = 160.0" in ui_text
    assert "VNM" in ui_text and "HPG" in ui_text and "VND" in ui_text
    assert "window.__FINDOC_GATEWAY_URL__" in ui_text

    # Verify simplified Consumer-First Native Web App mounted at Gateway `/`
    html_text = (REPO_ROOT / "src/gateway/ui/index.html").read_text(encoding="utf-8")
    css_text = (REPO_ROOT / "src/gateway/ui/styles.css").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "src/gateway/ui/app.js").read_text(encoding="utf-8")

    assert 'href="/ui/styles.css?v=0.6.0"' in html_text
    assert 'src="/ui/app.js?v=0.6.0"' in html_text
    assert "Be+Vietnam+Pro" in html_text
    assert "JetBrains+Mono" in html_text
    assert 'class="skip-link"' in html_text
    assert 'translate="no"' in html_text
    assert 'id="followup-chips"' in html_text
    assert "Be Vietnam Pro" in css_text
    assert "JetBrains Mono" in css_text
    assert "font-variant-numeric: tabular-nums" in css_text
    assert "text-wrap: balance" in css_text
    assert "touch-action: manipulation" in css_text
    assert "prefers-reduced-motion" in css_text
    assert "const HTTP_TIMEOUT_MS = 160000;" in js_text
    assert "AbortController" in js_text
    assert "resp.status === 429" in js_text
    assert "\\uFEFF" in js_text
    assert "buildFollowUpSuggestions" in js_text

    # Anti-jargon guard: consumer UI MUST NOT expose developer chrome or backend terms
    for forbidden_chrome in (
        "settings-panel",
        "gateway-url-input",
        "filter-ticker",
        "Redis",
        "Qdrant",
        "Swagger",
        "Pydantic",
        "Top-K",
        "/v1/ingest",
    ):
        assert (
            forbidden_chrome not in html_text
        ), f"Developer chrome leaked in UI: {forbidden_chrome}"
    assert "/v1/ingest" not in js_text

    s_default = GatewaySettings(_env_file=None)  # type: ignore[call-arg]
    assert s_default.cors_origins_list == ["*"]
    assert s_default.cors_allow_credentials is False
    s_scoped = GatewaySettings(
        _env_file=None,  # type: ignore[call-arg]
        cors_allow_origins="https://findoc.example.com",
    )
    assert s_scoped.cors_allow_credentials is True


def test_final_benchmark_summary_matches_verified_full_reports() -> None:
    from scripts.build_final_summary import build_final_summary_markdown

    committed = (REPO_ROOT / "reports/full/FINAL_BENCHMARK_SUMMARY.md").read_text(encoding="utf-8")
    regenerated = build_final_summary_markdown(REPO_ROOT / "reports/full")
    assert committed == regenerated, "FINAL_BENCHMARK_SUMMARY.md drifted from reports/full/*.json"


def test_gateway_settings_accepts_langfuse_base_url_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://jp.cloud.langfuse.com")
    s = GatewaySettings(_env_file=None)  # type: ignore[call-arg]
    assert s.langfuse_host == "https://jp.cloud.langfuse.com"

    s_direct = GatewaySettings(
        _env_file=None,  # type: ignore[call-arg]
        langfuse_host="https://eu.cloud.langfuse.com",
    )
    assert s_direct.langfuse_host == "https://eu.cloud.langfuse.com"


def test_seed_demo_cloud_limit_guard_upstash_rejection_and_curation(tmp_path: Path) -> None:
    assert validate_demo_page_limit(300) == 300
    assert validate_demo_page_limit(MAX_DEMO_PAGES) == MAX_DEMO_PAGES
    with pytest.raises(ValueError, match="1 GB Free Tier"):
        validate_demo_page_limit(501)
    with pytest.raises(ValueError):
        validate_demo_page_limit(0)

    with pytest.raises(RuntimeError, match="Upstash Redis is unsupported"):
        verify_redis_cloud_redisearch("rediss://default:secret@foo.upstash.io:6379")

    records_file = tmp_path / "records.jsonl"
    cache_file = tmp_path / "ocr_cache.jsonl"
    rec_rows = [
        {
            "record_id": "r1",
            "doc_id": "VNM_2024",
            "company_ticker": "VNM",
            "fiscal_year": 2024,
            "page_num": 5,
            "image_sha256": "s1",
        },
        {
            "record_id": "r2",
            "doc_id": "VNM_2024",
            "company_ticker": "VNM",
            "fiscal_year": 2024,
            "page_num": 1,
            "image_sha256": "s2",
        },
        {
            "record_id": "r3",
            "doc_id": "HPG_2024",
            "company_ticker": "HPG",
            "fiscal_year": 2024,
            "page_num": 3,
            "image_sha256": "s3",
        },
    ]
    cache_rows = [
        {
            "record_id": "r1",
            "image_sha256": "s1",
            "markdown": "| Chi tieu | 2024 |\n| --- | --- |\n| Tong tai san | 50000 |",
        },
        {"record_id": "r2", "image_sha256": "s2", "markdown": "Trang bia bao cao thuong nien VNM"},
        {
            "record_id": "r3",
            "image_sha256": "s3",
            "markdown": "| Chi tieu | 2024 |\n| --- | --- |\n| Doanh thu | 120000 |",
        },
    ]
    records_file.write_text("\n".join(json.dumps(r) for r in rec_rows), encoding="utf-8")
    cache_file.write_text("\n".join(json.dumps(r) for r in cache_rows), encoding="utf-8")

    selected = select_curated_vn30_pages(
        records_path=records_file, ocr_cache_path=cache_file, limit=2
    )
    assert len(selected) == 2
    assert {p.ticker for p in selected} == {"VNM", "HPG"}
    vnm_page = next(p for p in selected if p.ticker == "VNM")
    assert vnm_page.record_id == "r1"
    assert vnm_page.has_table is True
