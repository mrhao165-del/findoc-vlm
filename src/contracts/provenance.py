"""Mandatory provenance metadata header for all smoke and full benchmark reports."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS

RunMode = Literal["smoke", "full"]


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
        ).strip()
        return sha or "unknown", bool(porcelain)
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
