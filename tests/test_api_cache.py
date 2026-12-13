"""Unit tests for IdempotentAPICache (including schema_hash invalidation) and APIBudgetGuard."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.contracts import (
    APIBudgetGuard,
    BudgetExceededError,
    IdempotentAPICache,
    compute_bytes_sha256,
    compute_cache_key,
    compute_file_sha256,
)


def test_idempotent_cache_hit_persistence_and_schema_hash_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "api_responses.sqlite"
    img_hash = compute_bytes_sha256(b"fake-png-bytes-for-unit-test")

    key_v1 = compute_cache_key(
        model="gemini-2.5-flash",
        prompt="Extract financial table",
        image_hash=img_hash,
        schema_hash="schema_v1_sha",
    )
    key_v2 = compute_cache_key(
        model="gemini-2.5-flash",
        prompt="Extract financial table",
        image_hash=img_hash,
        schema_hash="schema_v2_sha",
    )
    assert key_v1 != key_v2

    cache = IdempotentAPICache(db_path)
    assert cache.get(key_v1) is None
    assert cache.misses == 1

    cache.put(
        cache_key=key_v1,
        model="gemini-2.5-flash",
        schema_hash="schema_v1_sha",
        response_text='{"statement_type": "balance_sheet"}',
        prompt_tokens=1200,
        completion_tokens=300,
        cost_usd=0.00042,
    )

    # New instance pointing to same SQLite file MUST resume cleanly at $0 marginal cost
    reopened = IdempotentAPICache(db_path)
    hit = reopened.get(key_v1)
    assert hit is not None
    assert hit.response_text == '{"statement_type": "balance_sheet"}'
    assert reopened.hits == 1

    # Changing schema_hash MUST cause a cache miss (prevents stale contract reuse)
    assert reopened.get(key_v2) is None
    assert reopened.misses == 1


def test_compute_file_sha256(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"findoc-vlm-sample")
    assert compute_file_sha256(sample) == compute_bytes_sha256(b"findoc-vlm-sample")


def test_budget_guard_enforces_hard_cap_and_dry_run_estimation() -> None:
    guard = APIBudgetGuard(max_budget_usd=0.50)
    guard.record_spend(0.30)
    assert pytest.approx(guard.remaining_usd) == 0.20

    # Projected 0.30 + 0.25 = 0.55 > 0.50 -> MUST raise BEFORE network call
    with pytest.raises(BudgetExceededError):
        guard.assert_can_spend(0.25)

    # Spend unchanged after rejected call
    assert pytest.approx(guard.spent_usd) == 0.30

    est = APIBudgetGuard.estimate_batch_cost(
        sample_count=20,
        cached_count=15,
        avg_input_tokens=2000,
        avg_output_tokens=500,
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
    )
    assert est["billable_count"] == 5
    assert est["est_input_tokens"] == 10_000
    assert est["est_output_tokens"] == 2_500
    assert est["est_cost_usd"] == pytest.approx(0.003)
