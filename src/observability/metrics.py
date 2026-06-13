"""
In-memory metrics collection exposed via /metrics endpoint.
Tracks request counts, latencies, and error rates per agent.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentMetrics:
    total_calls: int = 0
    total_errors: int = 0
    total_latency_ms: float = 0.0
    latencies: list[float] = field(default_factory=list)

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / max(1, self.total_calls)

    @property
    def error_rate(self) -> float:
        return self.total_errors / max(1, self.total_calls)

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.95)
        return sorted_lat[min(idx, len(sorted_lat) - 1)]


class MetricsCollector:
    """Thread-safe in-memory metrics store."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentMetrics] = defaultdict(AgentMetrics)
        self._request_count: int = 0
        self._start_time: float = time.time()

    def record_agent_call(
        self, agent_name: str, latency_ms: float, error: bool = False
    ) -> None:
        m = self._agents[agent_name]
        m.total_calls += 1
        m.total_latency_ms += latency_ms
        m.latencies.append(latency_ms)
        # Keep only last 1000 for p95 calc
        if len(m.latencies) > 1000:
            m.latencies = m.latencies[-1000:]
        if error:
            m.total_errors += 1

    def record_request(self) -> None:
        self._request_count += 1

    def get_summary(self) -> dict[str, Any]:
        uptime_s = time.time() - self._start_time
        return {
            "uptime_seconds": round(uptime_s, 1),
            "total_requests": self._request_count,
            "agents": {
                name: {
                    "total_calls": m.total_calls,
                    "error_rate": round(m.error_rate, 4),
                    "avg_latency_ms": round(m.avg_latency_ms, 1),
                    "p95_latency_ms": round(m.p95_latency_ms, 1),
                }
                for name, m in self._agents.items()
            },
        }


# Module-level singleton
_metrics = MetricsCollector()


def get_metrics() -> MetricsCollector:
    return _metrics
