"""Day 1: Cloud model endpoint contract validator, RBAC scope checks, 429 retry-after, and circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, Dict, List, Optional, Tuple

ALLOWED_LEAST_PRIVILEGE_ROLES = frozenset({
    "Cognitive Services OpenAI User",
    "Azure AI Inference Deployment Operator",
    "Azure AI Developer",
})

FORBIDDEN_OVERPRIVILEGED_ROLES = frozenset({
    "Owner",
    "Contributor",
    "User Access Administrator",
    "Cognitive Services OpenAI Contributor",
})

UNPINNED_VERSION_TOKENS = frozenset({"latest", "auto", "default", "preview", ""})
PINNED_VERSION_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}(?:-preview)?$|^\d+\.\d+\.\d+$")


@dataclass(frozen=True)
class DeploymentConfig:
    deployment_name: str
    model_name: str
    model_version: str
    endpoint_url: str
    auth_mode: str  # "managed_identity" | "api_key"
    rbac_roles: Tuple[str, ...] = ("Cognitive Services OpenAI User",)
    max_retries: int = 3
    circuit_breaker_threshold: int = 3
    fallback_deployment: Optional[str] = None


@dataclass
class ContractValidationResult:
    valid: bool
    violations: List[str] = field(default_factory=list)


def validate_deployment_contract(cfg: DeploymentConfig) -> ContractValidationResult:
    """Validate pinned versions, TLS endpoint, managed identity, and least-privilege RBAC."""
    violations: List[str] = []

    version = (cfg.model_version or "").strip().lower()
    if version in UNPINNED_VERSION_TOKENS or not PINNED_VERSION_PATTERN.match(version):
        violations.append(
            f"UNPINNED_MODEL_VERSION: '{cfg.model_version}' must be pinned (e.g. '2024-08-06' or '1.2.0')"
        )

    if not cfg.endpoint_url.startswith("https://"):
        violations.append(f"INSECURE_ENDPOINT: '{cfg.endpoint_url}' must use HTTPS")

    if cfg.auth_mode != "managed_identity":
        violations.append(
            f"INSECURE_AUTH_MODE: '{cfg.auth_mode}' forbidden in production; use 'managed_identity'"
        )

    if not cfg.rbac_roles:
        violations.append("MISSING_RBAC_ROLES: at least one least-privilege role is required")
    else:
        for role in cfg.rbac_roles:
            if role in FORBIDDEN_OVERPRIVILEGED_ROLES:
                violations.append(f"OVERPRIVILEGED_RBAC_ROLE: '{role}' violates least-privilege policy")
            elif role not in ALLOWED_LEAST_PRIVILEGE_ROLES:
                violations.append(f"UNKNOWN_RBAC_ROLE: '{role}' is not in approved least-privilege allowlist")

    if cfg.max_retries < 1 or cfg.max_retries > 5:
        violations.append(f"INVALID_RETRY_BOUND: max_retries={cfg.max_retries} must be between 1 and 5")

    if cfg.circuit_breaker_threshold < 1:
        violations.append("INVALID_CIRCUIT_BREAKER: threshold must be >= 1")

    return ContractValidationResult(valid=len(violations) == 0, violations=violations)


@dataclass
class SimulatedResponse:
    status_code: int
    body: Dict[str, object]
    headers: Dict[str, str] = field(default_factory=dict)


class CircuitBreaker:
    """Simple deterministic circuit breaker for cloud model endpoints."""

    def __init__(self, failure_threshold: int = 3) -> None:
        self.failure_threshold = failure_threshold
        self.consecutive_failures = 0
        self.is_open = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.is_open = True


class ResilientEndpointClient:
    """Executes inference calls with Retry-After 429 handling and circuit-breaker fallback."""

    def __init__(
        self,
        primary_config: DeploymentConfig,
        transport: Callable[[str, str], SimulatedResponse],
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.primary_config = primary_config
        self.transport = transport
        self.sleep_delays: List[float] = []
        self._sleep_fn = sleep_fn or self.sleep_delays.append
        self.breaker = CircuitBreaker(failure_threshold=primary_config.circuit_breaker_threshold)

    def invoke(self, prompt: str) -> Dict[str, object]:
        if self.breaker.is_open:
            return self._invoke_fallback(prompt, reason="circuit_open")

        attempts = 0
        max_attempts = self.primary_config.max_retries + 1

        while attempts < max_attempts:
            attempts += 1
            resp = self.transport(self.primary_config.deployment_name, prompt)

            if resp.status_code == 200:
                self.breaker.record_success()
                return {
                    "deployment": self.primary_config.deployment_name,
                    "fallback_used": False,
                    "attempts": attempts,
                    "body": resp.body,
                }

            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", "1"))
                if attempts < max_attempts:
                    self._sleep_fn(retry_after)
                    continue
                self.breaker.record_failure()
                break

            # 5xx or other non-retryable failure
            self.breaker.record_failure()
            if self.breaker.is_open:
                break

        return self._invoke_fallback(prompt, reason="primary_exhausted")

    def _invoke_fallback(self, prompt: str, reason: str) -> Dict[str, object]:
        if not self.primary_config.fallback_deployment:
            raise RuntimeError(f"Primary deployment failed ({reason}) and no fallback_deployment is configured")

        resp = self.transport(self.primary_config.fallback_deployment, prompt)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Fallback deployment '{self.primary_config.fallback_deployment}' failed with {resp.status_code}"
            )
        return {
            "deployment": self.primary_config.fallback_deployment,
            "fallback_used": True,
            "fallback_reason": reason,
            "body": resp.body,
        }
