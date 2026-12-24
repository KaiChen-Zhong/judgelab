"""Production-grade async execution runtime for LLM-as-a-Judge workloads.

Provides:
- Bounded concurrency via asyncio.Semaphore
- Token-bucket RPM rate limiting
- Content-addressed SQLite response caching (SHA-256)
- Crash-safe per-run checkpoint & resume
- Strict Dead Letter Queue (DLQ) for malformed/unparseable LLM outputs (never silently coerces to score=3)
- P50 / P95 / P99 latency, throughput QPS, cache-hit rate, and parse-failure rate telemetry
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from typing import Any, Awaitable, Callable, Sequence, TypeVar

import numpy as np

from judgelab.models import DLQItem, RuntimeTelemetry
from judgelab.storage import JudgeLabStorage

T = TypeVar("T")


class JudgeParseError(RuntimeError):
    """Raised when an LLM Judge output cannot be parsed or fails strict schema validation."""

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


def build_cache_key(parts: dict[str, Any]) -> str:
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AsyncTokenBucket:
    """Smooth async token-bucket rate limiter (requests per minute)."""

    def __init__(self, max_rpm: int | None = None) -> None:
        self.max_rpm = max_rpm
        self._rate = (max_rpm / 60.0) if max_rpm and max_rpm > 0 else None
        self._capacity = float(max(1, min(max_rpm or 1, 60)))
        self._tokens = self._capacity
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self._rate is None:
            return
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last = now
            if self._tokens < 1.0:
                wait_s = (1.0 - self._tokens) / self._rate
                await asyncio.sleep(wait_s)
                self._tokens = 0.0
                self._last = time.monotonic()
            else:
                self._tokens -= 1.0


class BatchExecutor:
    """Concurrent, cache-aware, checkpointed, DLQ-protected batch execution engine."""

    def __init__(
        self,
        *,
        max_concurrency: int = 16,
        max_rpm: int | None = None,
        storage: JudgeLabStorage | None = None,
        use_cache: bool = True,
        cache_ttl_seconds: int = 86400,
    ) -> None:
        self.max_concurrency = max(1, max_concurrency)
        self.rate_limiter = AsyncTokenBucket(max_rpm=max_rpm)
        self.storage = storage
        self.use_cache = use_cache and storage is not None
        self.cache_ttl_seconds = cache_ttl_seconds

    async def map_concurrent(
        self,
        items: Sequence[Any],
        worker_fn: Callable[[Any], Awaitable[T]],
        *,
        id_fn: Callable[[Any], str],
        cache_key_fn: Callable[[Any], str] | None = None,
        serialize_fn: Callable[[T], dict[str, Any]] | None = None,
        deserialize_fn: Callable[[dict[str, Any]], T] | None = None,
        judge_name: str = "unknown",
        run_id: str | None = None,
    ) -> tuple[list[T | None], RuntimeTelemetry]:
        """Execute worker_fn concurrently with semaphore, cache, checkpoint resume, and DLQ capture."""
        t_start = time.perf_counter()
        sem = asyncio.Semaphore(self.max_concurrency)
        effective_run_id = run_id or f"batch-{uuid.uuid4().hex[:8]}"

        existing_checkpoints: dict[str, dict[str, Any]] = {}
        if self.storage is not None and run_id is not None and deserialize_fn is not None:
            existing_checkpoints = await self.storage.load_checkpoints(run_id)

        results: list[T | None] = [None] * len(items)
        latencies: list[float] = []
        cache_hits = 0
        resumed = 0
        parse_repaired = 0
        parse_failures = 0
        dlq_count = 0
        total_cost = 0.0
        lock = asyncio.Lock()

        async def _run_one(idx: int, item: Any) -> None:
            nonlocal cache_hits, resumed, parse_repaired, parse_failures, dlq_count, total_cost
            sample_id = id_fn(item)

            # 1. Crash-safe Checkpoint Resume
            if sample_id in existing_checkpoints and deserialize_fn is not None:
                obj = deserialize_fn(existing_checkpoints[sample_id])
                results[idx] = obj
                async with lock:
                    resumed += 1
                return

            # 2. Persistent Content-Addressed Cache
            ckey = cache_key_fn(item) if cache_key_fn else None
            if self.use_cache and ckey and self.storage and deserialize_fn:
                cached = await self.storage.get_cache(ckey)
                if cached is not None:
                    obj = deserialize_fn(cached)
                    if hasattr(obj, "cache_hit"):
                        setattr(obj, "cache_hit", True)
                    if hasattr(obj, "cost_usd"):
                        setattr(obj, "cost_usd", 0.0)
                    results[idx] = obj
                    async with lock:
                        cache_hits += 1
                        latencies.append(0.5)
                    return

            # 3. Rate-limited Concurrent Execution
            async with sem:
                await self.rate_limiter.acquire()
                t0 = time.perf_counter()
                try:
                    obj = await worker_fn(item)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    results[idx] = obj
                    if serialize_fn is not None and self.storage is not None:
                        payload = serialize_fn(obj)
                        if self.use_cache and ckey:
                            await self.storage.set_cache(
                                ckey, judge_name, payload, ttl_seconds=self.cache_ttl_seconds
                            )
                        if run_id is not None:
                            await self.storage.save_checkpoint(run_id, sample_id, payload)
                    async with lock:
                        latencies.append(getattr(obj, "latency_ms", elapsed_ms) or elapsed_ms)
                        total_cost += float(getattr(obj, "cost_usd", 0.0) or 0.0)
                        if getattr(obj, "parse_repaired", False):
                            parse_repaired += 1
                except JudgeParseError as exc:
                    dlq_item = DLQItem(
                        dlq_id=f"dlq-{uuid.uuid4().hex[:10]}",
                        run_id=effective_run_id,
                        sample_id=sample_id,
                        judge_name=judge_name,
                        error_type="JudgeParseError",
                        error_message=str(exc),
                        raw_output=exc.raw_output[:1000],
                    )
                    if self.storage is not None:
                        await self.storage.save_dlq(dlq_item)
                    async with lock:
                        parse_failures += 1
                        dlq_count += 1
                except Exception as exc:
                    dlq_item = DLQItem(
                        dlq_id=f"dlq-{uuid.uuid4().hex[:10]}",
                        run_id=effective_run_id,
                        sample_id=sample_id,
                        judge_name=judge_name,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                    if self.storage is not None:
                        await self.storage.save_dlq(dlq_item)
                    async with lock:
                        dlq_count += 1

        await asyncio.gather(*(_run_one(i, it) for i, it in enumerate(items)))

        wall_ms = max(0.01, (time.perf_counter() - t_start) * 1000.0)
        n = len(items)
        succeeded = sum(1 for r in results if r is not None)
        p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
        p99 = float(np.percentile(latencies, 99)) if latencies else 0.0
        qps = (n / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0
        cost_1k = (total_cost / max(n, 1)) * 1000.0

        telemetry = RuntimeTelemetry(
            total_requests=n,
            succeeded=succeeded,
            cache_hits=cache_hits,
            cache_hit_rate=round(cache_hits / max(n, 1), 4),
            resumed_from_checkpoint=resumed,
            parse_repaired_count=parse_repaired,
            parse_failures=parse_failures,
            parse_failure_rate=round(parse_failures / max(n, 1), 4),
            dlq_count=dlq_count,
            latency_p50_ms=round(p50, 2),
            latency_p95_ms=round(p95, 2),
            latency_p99_ms=round(p99, 2),
            wall_time_ms=round(wall_ms, 2),
            throughput_qps=round(qps, 2),
            total_cost_usd=round(total_cost, 6),
            cost_per_1k_evals_usd=round(cost_1k, 4),
        )
        return results, telemetry
