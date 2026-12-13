"""Shared resilient Hugging Face Hub download and tree-listing helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError


def is_permanent_hf_http_error(exc: Exception) -> bool:
    """Return True on HTTP 400/401/403/404 where retrying cannot succeed."""
    return (
        isinstance(exc, HfHubHTTPError)
        and exc.response is not None
        and exc.response.status_code in (400, 401, 403, 404)
    )


def compute_backoff_seconds(exc: Exception, attempt: int) -> float:
    """Compute bounded exponential backoff honoring Retry-After headers on HTTP 429."""
    scale = float(1 << attempt)
    if (
        isinstance(exc, HfHubHTTPError)
        and exc.response is not None
        and exc.response.status_code == 429
    ):
        retry_after = exc.response.headers.get("Retry-After")
        if retry_after:
            try:
                parsed = float(retry_after)
                return max(5.0, min(120.0, parsed))
            except ValueError:
                pass
        return min(60.0, 10.0 * scale)
    if "429" in str(exc):
        return min(60.0, 10.0 * scale)
    return min(30.0, 1.5 * scale)


def retry_hf_download(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "dataset",
    prefer_local_cache: bool = True,
    local_dir: Path | None = None,
) -> Path:
    """Download an HF Hub file with local cache lookup and transient disconnect retries."""
    if prefer_local_cache:
        if local_dir is not None:
            candidate = local_dir / filename
            if candidate.exists() and candidate.stat().st_size > 0:
                return candidate
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_files_only=True,
            )
            return Path(local)
        except (LocalEntryNotFoundError, FileNotFoundError, OSError):
            pass

    last_err: Exception | None = None
    for attempt in range(7):
        try:
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": repo_type,
            }
            if local_dir is not None:
                local_dir.mkdir(parents=True, exist_ok=True)
                kwargs["local_dir"] = local_dir
            local = hf_hub_download(**kwargs)
            return Path(local)
        except Exception as exc:  # noqa: BLE001
            # Fail fast on permanent 4xx or Windows MAX_PATH (WinError 3 / 206)
            win_err = getattr(exc, "winerror", None)
            if is_permanent_hf_http_error(exc) or win_err in (3, 206):
                raise
            last_err = exc
            if attempt == 6:
                break
            time.sleep(compute_backoff_seconds(exc, attempt))
    raise RuntimeError(f"Failed downloading {repo_id}/{filename}: {last_err}")


def retry_list_repo_tree(
    api: HfApi,
    *,
    repo_id: str,
    path_in_repo: str,
    recursive: bool,
    repo_type: str = "dataset",
) -> list[Any]:
    """List an HF Hub folder tree with retries on transient disconnects/429s."""
    last_err: Exception | None = None
    for attempt in range(7):
        try:
            return list(
                api.list_repo_tree(
                    repo_id=repo_id,
                    path_in_repo=path_in_repo,
                    repo_type=repo_type,
                    recursive=recursive,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if is_permanent_hf_http_error(exc):
                raise
            last_err = exc
            if attempt == 6:
                break
            time.sleep(compute_backoff_seconds(exc, attempt))
    raise RuntimeError(f"Failed listing {repo_id}/{path_in_repo}: {last_err}")
