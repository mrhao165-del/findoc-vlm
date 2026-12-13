"""Idempotent local paid-API response cache and hard USD budget guard (AGENTS.md Section 4.3)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.contracts.constants import DEFAULT_MAX_API_BUDGET_USD


class BudgetExceededError(RuntimeError):
    """Raised BEFORE making a paid API call that would breach `--max-budget-usd`."""


class CachedAPIResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_key: str
    model: str
    schema_hash: str
    response_text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    created_at_utc: str


def compute_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_cache_key(
    *,
    model: str,
    prompt: str,
    image_hash: str,
    schema_hash: str,
) -> str:
    """Deterministic `sha256(model + prompt + image_hash + schema_hash)` key."""
    payload = json.dumps(
        [model, prompt, image_hash, schema_hash],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class IdempotentAPICache:
    """SQLite-backed local response cache so interrupted paid runs resume at $0 cost."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_responses (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    schema_hash TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )

    def get(self, cache_key: str) -> CachedAPIResponse | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT cache_key, model, schema_hash, response_text,
                       prompt_tokens, completion_tokens, cost_usd, created_at_utc
                FROM api_responses
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return CachedAPIResponse(
            cache_key=row[0],
            model=row[1],
            schema_hash=row[2],
            response_text=row[3],
            prompt_tokens=row[4],
            completion_tokens=row[5],
            cost_usd=row[6],
            created_at_utc=row[7],
        )

    def put(
        self,
        *,
        cache_key: str,
        model: str,
        schema_hash: str,
        response_text: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> CachedAPIResponse:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        entry = CachedAPIResponse(
            cache_key=cache_key,
            model=model,
            schema_hash=schema_hash,
            response_text=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            created_at_utc=now,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO api_responses (
                    cache_key, model, schema_hash, response_text,
                    prompt_tokens, completion_tokens, cost_usd, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.cache_key,
                    entry.model,
                    entry.schema_hash,
                    entry.response_text,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.cost_usd,
                    entry.created_at_utc,
                ),
            )
        return entry


class APIBudgetGuard:
    """Hard USD circuit-breaker for paid Frontier API invocations."""

    def __init__(self, max_budget_usd: float = DEFAULT_MAX_API_BUDGET_USD) -> None:
        if max_budget_usd < 0:
            raise ValueError("max_budget_usd must be non-negative")
        self.max_budget_usd = max_budget_usd
        self.spent_usd: float = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(self.max_budget_usd - self.spent_usd, 0.0)

    def assert_can_spend(self, estimated_cost_usd: float) -> None:
        if estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be non-negative")
        projected = self.spent_usd + estimated_cost_usd
        if projected > self.max_budget_usd + 1e-12:
            raise BudgetExceededError(
                f"Projected API spend ${projected:.4f} exceeds hard cap "
                f"--max-budget-usd=${self.max_budget_usd:.4f} "
                f"(already spent: ${self.spent_usd:.4f}). Aborting before network call."
            )

    def record_spend(self, actual_cost_usd: float) -> None:
        self.assert_can_spend(actual_cost_usd)
        self.spent_usd += actual_cost_usd

    @staticmethod
    def estimate_batch_cost(
        *,
        sample_count: int,
        avg_input_tokens: int,
        avg_output_tokens: int,
        input_usd_per_1m: float,
        output_usd_per_1m: float,
        cached_count: int = 0,
    ) -> dict[str, float | int]:
        billable = max(sample_count - cached_count, 0)
        total_input = billable * avg_input_tokens
        total_output = billable * avg_output_tokens
        est_usd = (
            (total_input / 1_000_000.0) * input_usd_per_1m
            + (total_output / 1_000_000.0) * output_usd_per_1m
        )
        return {
            "sample_count": sample_count,
            "cached_count": cached_count,
            "billable_count": billable,
            "est_input_tokens": total_input,
            "est_output_tokens": total_output,
            "est_cost_usd": round(est_usd, 6),
        }
