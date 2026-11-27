"""Day 7 Lab Tests: Multi-metric Cloud AI CI/CD Release Gate pass/fail enforcement."""

import importlib.util
from pathlib import Path
import unittest

GATE_PATH = Path(__file__).resolve().parent / "gate.py"
spec = importlib.util.spec_from_file_location("cloud_ai_gate", GATE_PATH)
assert spec and spec.loader
gate_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_mod)


class TestCloudAIReleaseGate(unittest.TestCase):
    def _healthy_metrics(self) -> dict:
        return {
            "endpoint_contract_valid": True,
            "judge_cohens_kappa": 0.82,
            "safety_false_negative_rate": 0.0,
            "safety_false_positive_rate": 0.02,
            "rag_recall_at_k": 0.96,
            "rag_acl_leaks": 0,
            "has_breaking_regression": False,
            "p95_latency_ms": 920.0,
            "cost_per_1k_requests_usd": 4.20,
        }

    def test_release_gate_passes_when_all_slos_hold(self) -> None:
        verdict = gate_mod.evaluate_release_metrics(self._healthy_metrics())
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["blocking_reasons"], [])

    def test_release_gate_blocks_on_acl_leak_safety_fnr_or_cost_breach(self) -> None:
        failing = self._healthy_metrics()
        failing["rag_acl_leaks"] = 1
        failing["safety_false_negative_rate"] = 0.05
        failing["cost_per_1k_requests_usd"] = 19.5

        verdict = gate_mod.evaluate_release_metrics(failing)
        self.assertFalse(verdict["passed"])
        self.assertTrue(any("RAG_ACL_LEAK_DETECTED" in r for r in verdict["blocking_reasons"]))
        self.assertTrue(any("SAFETY_FNR_BREACH" in r for r in verdict["blocking_reasons"]))
        self.assertTrue(any("COST_SLO_BREACH" in r for r in verdict["blocking_reasons"]))


if __name__ == "__main__":
    unittest.main()
