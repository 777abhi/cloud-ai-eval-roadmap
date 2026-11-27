"""Day 6: OpenTelemetry GenAI semantic attributes, p95 latency & token-cost SLO budgets, and rolling drift alerting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence

REQUIRED_OTEL_GENAI_ATTRS = (
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
)

# USD per 1,000 tokens (illustrative cloud deployment pricing)
DEFAULT_MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-2024-08-06": {"input_per_1k": 0.0025, "output_per_1k": 0.0100},
    "gpt-4o-mini-2024-07-18": {"input_per_1k": 0.00015, "output_per_1k": 0.0006},
}


@dataclass(frozen=True)
class GenAISpan:
    trace_id: str
    span_id: str
    attributes: Dict[str, Any]
    latency_ms: float
    quality_score: float


def validate_otel_genai_span(span: GenAISpan) -> List[str]:
    """Validate OpenTelemetry GenAI semantic conventions on an LLM inference span."""
    errors: List[str] = []
    for attr in REQUIRED_OTEL_GENAI_ATTRS:
        if attr not in span.attributes or span.attributes[attr] in (None, ""):
            errors.append(f"MISSING_ATTR:{attr}")

    in_tok = span.attributes.get("gen_ai.usage.input_tokens")
    out_tok = span.attributes.get("gen_ai.usage.output_tokens")
    if isinstance(in_tok, int) and in_tok < 0:
        errors.append("NEGATIVE_INPUT_TOKENS")
    if isinstance(out_tok, int) and out_tok < 0:
        errors.append("NEGATIVE_OUTPUT_TOKENS")
    if span.latency_ms < 0:
        errors.append("NEGATIVE_LATENCY")
    return errors


def compute_span_cost_usd(
    span: GenAISpan, pricing_table: Dict[str, Dict[str, float]] = DEFAULT_MODEL_PRICING
) -> float:
    model = str(span.attributes.get("gen_ai.request.model", ""))
    if model not in pricing_table:
        raise KeyError(f"Unknown model pricing for '{model}'")
    rates = pricing_table[model]
    in_tok = int(span.attributes.get("gen_ai.usage.input_tokens", 0))
    out_tok = int(span.attributes.get("gen_ai.usage.output_tokens", 0))
    cost = (in_tok / 1000.0) * rates["input_per_1k"] + (out_tok / 1000.0) * rates["output_per_1k"]
    return round(cost, 8)


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return round(ordered[rank], 2)


def evaluate_slo_budget(
    spans: Sequence[GenAISpan],
    p95_latency_ms_max: float = 1500.0,
    max_cost_per_1k_requests_usd: float = 12.0,
    pricing_table: Dict[str, Dict[str, float]] = DEFAULT_MODEL_PRICING,
) -> Dict[str, Any]:
    """Evaluate telemetry spans against p95 latency and projected cost-per-1k-requests SLO budgets."""
    if not spans:
        raise ValueError("spans must not be empty")

    p95_ms = percentile([s.latency_ms for s in spans], 95.0)
    total_cost = sum(compute_span_cost_usd(s, pricing_table) for s in spans)
    cost_per_1k = round((total_cost / len(spans)) * 1000.0, 4)

    breaches: List[str] = []
    if p95_ms > p95_latency_ms_max:
        breaches.append(f"P95_LATENCY_BREACH:{p95_ms}ms>{p95_latency_ms_max}ms")
    if cost_per_1k > max_cost_per_1k_requests_usd:
        breaches.append(f"COST_BUDGET_BREACH:${cost_per_1k}>${max_cost_per_1k_requests_usd}")

    return {
        "passed": len(breaches) == 0,
        "p95_latency_ms": p95_ms,
        "cost_per_1k_requests_usd": cost_per_1k,
        "breaches": breaches,
    }


def evaluate_rolling_drift(
    baseline_spans: Sequence[GenAISpan],
    current_spans: Sequence[GenAISpan],
    max_quality_drop: float = 0.25,
    max_cost_spike_pct: float = 25.0,
    pricing_table: Dict[str, Dict[str, float]] = DEFAULT_MODEL_PRICING,
) -> Dict[str, Any]:
    """Detect rolling-window quality degradation and token-cost spikes."""
    if not baseline_spans or not current_spans:
        raise ValueError("Both baseline_spans and current_spans must be non-empty")

    base_q = sum(s.quality_score for s in baseline_spans) / len(baseline_spans)
    curr_q = sum(s.quality_score for s in current_spans) / len(current_spans)
    quality_delta = round(curr_q - base_q, 4)

    base_cost = sum(compute_span_cost_usd(s, pricing_table) for s in baseline_spans) / len(baseline_spans)
    curr_cost = sum(compute_span_cost_usd(s, pricing_table) for s in current_spans) / len(current_spans)
    cost_change_pct = round(((curr_cost - base_cost) / base_cost) * 100.0, 2) if base_cost > 0 else 0.0

    alerts: List[str] = []
    if quality_delta < -max_quality_drop:
        alerts.append(f"QUALITY_DRIFT_ALERT:delta={quality_delta}")
    if cost_change_pct > max_cost_spike_pct:
        alerts.append(f"COST_DRIFT_ALERT:change=+{cost_change_pct}%")

    return {
        "drift_detected": len(alerts) > 0,
        "quality_delta": quality_delta,
        "cost_change_pct": cost_change_pct,
        "alerts": alerts,
    }
