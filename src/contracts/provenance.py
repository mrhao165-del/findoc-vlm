"""Mandatory provenance metadata header for all smoke and full benchmark reports."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS

RunMode = Literal["smoke", "full"]


def normalize_cross_platform_path(raw_path: str | Path) -> Path:
    """Resolve manifests containing Windows backslashes cleanly on Linux Colab."""
    return Path(str(raw_path).replace("\\", "/"))


def detect_runtime_gpu_label(requested: str, *, fallback_cpu_label: str = "CPU") -> str:
    """Resolve `auto` GPU provenance label via CUDA device properties or `nvidia-smi`."""
    if requested.strip().lower() != "auto":
        return requested
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = max(1, round(props.total_memory / float(1024**3)))
            name_clean = "-".join(str(props.name).split())
            return f"{name_clean}-{vram_gb}GB"
    except ImportError:
        pass
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                name_clean = "-".join(parts[0].split())
                vram_gb = max(1, round(float(parts[1]) / 1024.0))
                return f"{name_clean}-{vram_gb}GB"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return fallback_cpu_label


class ReportProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    git_commit: str
    git_dirty: bool
    dvc_data_hash: str
    mode: RunMode
    gpu_type: str
    sample_size: int = Field(..., ge=0)
    image_dpi: int = IMAGE_DPI
    vlm_min_pixels: int = VLM_MIN_PIXELS
    vlm_max_pixels: int = VLM_MAX_PIXELS
    timestamp_utc: str


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provenance: ReportProvenance
    metrics: dict[str, Any] = Field(default_factory=dict)


def _is_non_report_dirty_line(line: str) -> bool:
    """Ignore newly written `reports/` artifacts so sequential benchmarks stay `git_dirty=False`."""
    stripped = line.strip()
    if not stripped:
        return False
    # `git status --porcelain` format: `XY path` or `XY orig -> new`
    path_part = stripped[2:].strip() if len(stripped) > 2 else stripped
    if " -> " in path_part:
        path_part = path_part.split(" -> ", 1)[1].strip()
    norm = path_part.strip('"').replace("\\", "/")
    return not (norm == "reports" or norm.startswith("reports/"))


def _git_info(repo_root: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        is_dirty = any(_is_non_report_dirty_line(ln) for ln in porcelain.splitlines())
        return sha or "unknown", is_dirty
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def build_provenance(
    *,
    mode: RunMode,
    gpu_type: str,
    sample_size: int,
    dvc_data_hash: str,
    repo_root: Path | None = None,
) -> ReportProvenance:
    """Create a provenance header stamped with live Git metadata and locked pixel constants."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    git_commit, git_dirty = _git_info(root)
    return ReportProvenance(
        git_commit=git_commit,
        git_dirty=git_dirty,
        dvc_data_hash=dvc_data_hash,
        mode=mode,
        gpu_type=gpu_type,
        sample_size=sample_size,
        image_dpi=IMAGE_DPI,
        vlm_min_pixels=VLM_MIN_PIXELS,
        vlm_max_pixels=VLM_MAX_PIXELS,
        timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )


def resolve_mlflow_tracking_uri(repo_root: Path) -> tuple[str, bool]:
    """Return `(tracking_uri, used_local_fallback)` respecting DagsHub or `./mlruns`."""
    raw = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    is_placeholder = not raw or "<username>" in raw
    if "dagshub.com" in raw and not (
        os.environ.get("MLFLOW_TRACKING_USERNAME", "").strip()
        and os.environ.get("MLFLOW_TRACKING_PASSWORD", "").strip()
    ):
        is_placeholder = True

    if is_placeholder:
        local_dir = (repo_root / "mlruns").resolve()
        local_dir.mkdir(parents=True, exist_ok=True)
        # mlflow>=3.18 requires explicit opt-in for local file-store URIs
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        return local_dir.as_uri(), True
    if raw.lower().startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        return raw, True
    return raw, False
