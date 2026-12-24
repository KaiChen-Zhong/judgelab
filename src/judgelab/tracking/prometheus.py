"""Zero-dependency Prometheus text exposition metrics registry for JudgeLab production observability."""

from __future__ import annotations

from collections import defaultdict
from threading import Lock


LATENCY_BUCKETS_MS = (10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0)


class PrometheusMetrics:
    """Thread-safe in-process Prometheus metrics collector exposed at GET /metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.requests_total: dict[str, int] = defaultdict(int)
        self.cache_hits_total: dict[str, int] = defaultdict(int)
        self.dlq_total: dict[str, int] = defaultdict(int)
        self.cascade_tier_total: dict[str, int] = defaultdict(int)
        self.cost_usd_total: dict[str, float] = defaultdict(float)
        self.judge_kappa: dict[str, float] = {}
        self.drift_psi: dict[str, float] = {}
        self.latency_buckets: dict[float, int] = {b: 0 for b in LATENCY_BUCKETS_MS}
        self.latency_count: int = 0
        self.latency_sum_ms: float = 0.0

    def observe_request(
        self,
        judge_name: str,
        *,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        cache_hit: bool = False,
        dlq: bool = False,
        tier: str | None = None,
    ) -> None:
        with self._lock:
            self.requests_total[judge_name] += 1
            if cache_hit:
                self.cache_hits_total[judge_name] += 1
            if dlq:
                self.dlq_total[judge_name] += 1
            if tier:
                self.cascade_tier_total[tier] += 1
            self.cost_usd_total[judge_name] += cost_usd
            if latency_ms > 0:
                self.latency_count += 1
                self.latency_sum_ms += latency_ms
                for b in LATENCY_BUCKETS_MS:
                    if latency_ms <= b:
                        self.latency_buckets[b] += 1

    def set_judge_kappa(self, judge_name: str, kappa: float) -> None:
        with self._lock:
            self.judge_kappa[judge_name] = kappa

    def set_drift_psi(self, judge_name: str, psi: float) -> None:
        with self._lock:
            self.drift_psi[judge_name] = psi

    def render_prometheus_text(self) -> str:
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP judgelab_requests_total Total Judge evaluation requests processed.")
            lines.append("# TYPE judgelab_requests_total counter")
            for k, v in sorted(self.requests_total.items()):
                lines.append(f'judgelab_requests_total{{judge="{k}"}} {v}')

            lines.append("# HELP judgelab_cache_hits_total Total Judge content-addressed cache hits.")
            lines.append("# TYPE judgelab_cache_hits_total counter")
            for k, v in sorted(self.cache_hits_total.items()):
                lines.append(f'judgelab_cache_hits_total{{judge="{k}"}} {v}')

            lines.append("# HELP judgelab_dlq_total Total malformed or failed judgments routed to DLQ.")
            lines.append("# TYPE judgelab_dlq_total counter")
            for k, v in sorted(self.dlq_total.items()):
                lines.append(f'judgelab_dlq_total{{judge="{k}"}} {v}')

            lines.append("# HELP judgelab_cascade_tier_total Cascade routing counts per tier.")
            lines.append("# TYPE judgelab_cascade_tier_total counter")
            for k, v in sorted(self.cascade_tier_total.items()):
                lines.append(f'judgelab_cascade_tier_total{{tier="{k}"}} {v}')

            lines.append("# HELP judgelab_cost_usd_total Cumulative Judge API spend in USD.")
            lines.append("# TYPE judgelab_cost_usd_total counter")
            for k, v in sorted(self.cost_usd_total.items()):
                lines.append(f'judgelab_cost_usd_total{{judge="{k}"}} {v:.6f}')

            lines.append("# HELP judgelab_judge_kappa Latest measured quadratic Cohen kappa against Golden Set.")
            lines.append("# TYPE judgelab_judge_kappa gauge")
            for k, v in sorted(self.judge_kappa.items()):
                lines.append(f'judgelab_judge_kappa{{judge="{k}"}} {v:.4f}')

            lines.append("# HELP judgelab_drift_psi Latest Population Stability Index (PSI) score drift.")
            lines.append("# TYPE judgelab_drift_psi gauge")
            for k, v in sorted(self.drift_psi.items()):
                lines.append(f'judgelab_drift_psi{{judge="{k}"}} {v:.4f}')

            lines.append("# HELP judgelab_latency_ms Judge evaluation latency histogram in milliseconds.")
            lines.append("# TYPE judgelab_latency_ms histogram")
            for b in LATENCY_BUCKETS_MS:
                lines.append(f'judgelab_latency_ms_bucket{{le="{b}"}} {self.latency_buckets[b]}')
            lines.append(f'judgelab_latency_ms_bucket{{le="+Inf"}} {self.latency_count}')
            lines.append(f"judgelab_latency_ms_sum {self.latency_sum_ms:.2f}")
            lines.append(f"judgelab_latency_ms_count {self.latency_count}")

        return "\n".join(lines) + "\n"
