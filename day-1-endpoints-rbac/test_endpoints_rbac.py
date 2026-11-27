"""Day 1 Lab Tests: Cloud Model Endpoint Contract, RBAC Least-Privilege, 429 Retry-After & Circuit Breaker."""

import unittest

from cloudaieval.endpoints import (
    DeploymentConfig,
    ResilientEndpointClient,
    SimulatedResponse,
    validate_deployment_contract,
)


class TestEndpointsAndRBAC(unittest.TestCase):
    def _valid_config(self) -> DeploymentConfig:
        return DeploymentConfig(
            deployment_name="policy-qa-gpt4o-prod",
            model_name="gpt-4o",
            model_version="2024-08-06",
            endpoint_url="https://finserv-ai-foundry.openai.azure.com/",
            auth_mode="managed_identity",
            rbac_roles=("Cognitive Services OpenAI User",),
            max_retries=3,
            circuit_breaker_threshold=2,
            fallback_deployment="policy-qa-gpt4o-mini-dr",
        )

    def test_valid_pinned_managed_identity_contract_passes(self) -> None:
        result = validate_deployment_contract(self._valid_config())
        self.assertTrue(result.valid, f"Expected valid contract, got: {result.violations}")
        self.assertEqual(result.violations, [])

    def test_unpinned_latest_version_is_rejected(self) -> None:
        cfg = DeploymentConfig(
            deployment_name="policy-qa-prod",
            model_name="gpt-4o",
            model_version="latest",
            endpoint_url="https://finserv-ai-foundry.openai.azure.com/",
            auth_mode="managed_identity",
            rbac_roles=("Cognitive Services OpenAI User",),
        )
        result = validate_deployment_contract(cfg)
        self.assertFalse(result.valid)
        self.assertTrue(any("UNPINNED_MODEL_VERSION" in v for v in result.violations))

    def test_api_key_auth_and_overprivileged_rbac_are_rejected(self) -> None:
        cfg = DeploymentConfig(
            deployment_name="claims-assistant",
            model_name="gpt-4o",
            model_version="2024-08-06",
            endpoint_url="http://insecure-endpoint.local",
            auth_mode="api_key",
            rbac_roles=("Owner", "Contributor"),
        )
        result = validate_deployment_contract(cfg)
        self.assertFalse(result.valid)
        self.assertTrue(any("INSECURE_ENDPOINT" in v for v in result.violations))
        self.assertTrue(any("INSECURE_AUTH_MODE" in v for v in result.violations))
        self.assertTrue(any("OVERPRIVILEGED_RBAC_ROLE" in v for v in result.violations))

    def test_429_rate_limit_honors_retry_after_and_recovers(self) -> None:
        call_count = {"n": 0}

        def transport(deployment: str, prompt: str) -> SimulatedResponse:
            call_count["n"] += 1
            if call_count["n"] <= 2:
                return SimulatedResponse(status_code=429, body={"error": "rate_limited"}, headers={"Retry-After": "2.5"})
            return SimulatedResponse(status_code=200, body={"answer": "Disputes may be filed within 60 days."})

        client = ResilientEndpointClient(self._valid_config(), transport=transport)
        resp = client.invoke("How many days do I have to file a billing dispute?")

        self.assertFalse(resp["fallback_used"])
        self.assertEqual(resp["attempts"], 3)
        self.assertEqual(client.sleep_delays, [2.5, 2.5])
        self.assertFalse(client.breaker.is_open)

    def test_circuit_breaker_opens_and_routes_to_fallback_deployment(self) -> None:
        calls = []

        def transport(deployment: str, prompt: str) -> SimulatedResponse:
            calls.append(deployment)
            if deployment == "policy-qa-gpt4o-prod":
                return SimulatedResponse(status_code=503, body={"error": "service_unavailable"})
            return SimulatedResponse(status_code=200, body={"answer": "Fallback policy summary."})

        client = ResilientEndpointClient(self._valid_config(), transport=transport)
        first = client.invoke("Summarize wire transfer limits.")
        self.assertTrue(first["fallback_used"])
        self.assertEqual(first["deployment"], "policy-qa-gpt4o-mini-dr")
        self.assertTrue(client.breaker.is_open)

        # Next call should short-circuit directly to fallback without calling primary
        calls.clear()
        second = client.invoke("Summarize wire transfer limits again.")
        self.assertTrue(second["fallback_used"])
        self.assertEqual(second["fallback_reason"], "circuit_open")
        self.assertEqual(calls, ["policy-qa-gpt4o-mini-dr"])


if __name__ == "__main__":
    unittest.main()
