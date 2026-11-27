"""Day 6 Lab Tests: OpenTelemetry GenAI Semantic Attributes, p95 Latency & Cost SLO Budgets, and Rolling Drift Alerts."""

import unittest

from cloudaieval.telemetry import (
    GenAISpan,
    evaluate_rolling_drift,
    evaluate_slo_budget,
    validate_otel_genai_span,
)


def _make_span(
    idx: int,
    input_tokens: int = 800,
    output_tokens: int = 250,
    latency_ms: float = 620.0,
    quality_score: float = 4.6,
    model: str = "gpt-4o-2024-08-06",
) -> GenAISpan:
    return GenAISpan(
        trace_id=f"trace-{idx:04d}",
        span_id=f"span-{idx:04d}",
        attributes={
            "gen_ai.system": "azure.ai.inference",
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "gen_ai.response.finish_reasons": ["stop"],
        },
        latency_ms=latency_ms,
        quality_score=quality_score,
    )


class TestGenAITelemetryAndDrift(unittest.TestCase):
    def test_otel_genai_semantic_attributes_validation(self) -> None:
        valid_span = _make_span(1)
        self.assertEqual(validate_otel_genai_span(valid_span), [])

        invalid_span = GenAISpan(
            trace_id="trace-bad",
            span_id="span-bad",
            attributes={"gen_ai.system": "azure.ai.inference", "gen_ai.usage.input_tokens": -5},
            latency_ms=-10.0,
            quality_score=4.0,
        )
        errors = validate_otel_genai_span(invalid_span)
        self.assertIn("MISSING_ATTR:gen_ai.request.model", errors)
        self.assertIn("MISSING_ATTR:gen_ai.usage.output_tokens", errors)
        self.assertIn("NEGATIVE_INPUT_TOKENS", errors)
        self.assertIn("NEGATIVE_LATENCY", errors)

    def test_slo_budget_passes_healthy_window_and_flags_latency_or_cost_breach(self) -> None:
        healthy = [_make_span(i, input_tokens=700, output_tokens=200, latency_ms=500 + i * 20) for i in range(20)]
        ok = evaluate_slo_budget(healthy, p95_latency_ms_max=1200.0, max_cost_per_1k_requests_usd=10.0)
        self.assertTrue(ok["passed"], f"Expected healthy SLO pass, got: {ok}")

        over_budget = [_make_span(i, input_tokens=4000, output_tokens=1500, latency_ms=2100.0) for i in range(20)]
        bad = evaluate_slo_budget(over_budget, p95_latency_ms_max=1200.0, max_cost_per_1k_requests_usd=10.0)
        self.assertFalse(bad["passed"])
        self.assertTrue(any("P95_LATENCY_BREACH" in b for b in bad["breaches"]))
        self.assertTrue(any("COST_BUDGET_BREACH" in b for b in bad["breaches"]))

    def test_rolling_window_quality_and_cost_drift_alerts(self) -> None:
        baseline = [_make_span(i, input_tokens=800, output_tokens=200, quality_score=4.7) for i in range(10)]
        stable = [_make_span(i, input_tokens=820, output_tokens=210, quality_score=4.6) for i in range(10)]
        stable_report = evaluate_rolling_drift(baseline, stable)
        self.assertFalse(stable_report["drift_detected"])

        drifted = [_make_span(i, input_tokens=1600, output_tokens=500, quality_score=4.1) for i in range(10)]
        drift_report = evaluate_rolling_drift(baseline, drifted, max_quality_drop=0.25, max_cost_spike_pct=25.0)
        self.assertTrue(drift_report["drift_detected"])
        self.assertTrue(any("QUALITY_DRIFT_ALERT" in a for a in drift_report["alerts"]))
        self.assertTrue(any("COST_DRIFT_ALERT" in a for a in drift_report["alerts"]))


if __name__ == "__main__":
    unittest.main()
