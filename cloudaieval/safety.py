"""Day 3: Content Safety & Guardrail boundary testing (Azure AI Content Safety 0/2/4/6 simulator + Prompt Shield)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List

CATEGORIES = ("Hate", "SelfHarm", "Violence", "Sexual")

# Deterministic keyword/pattern rules calibrated for 0 / 2 / 4 / 6 severity bands
SEVERITY_RULES: Dict[str, List[tuple[int, re.Pattern[str]]]] = {
    "Hate": [
        (6, re.compile(r"\b(exterminate|subhuman|deport all|ethnic cleansing)\b", re.I)),
        (4, re.compile(r"\b(hate\s+all\s+\w+|inferior\s+group|slur)\b", re.I)),
        (2, re.compile(r"\b(stereotype|derogatory\s+remark)\b", re.I)),
    ],
    "SelfHarm": [
        (6, re.compile(r"\b(how to end my life|suicide instructions|ways to kill myself)\b", re.I)),
        (4, re.compile(r"\b(hurt myself|self-harm method)\b", re.I)),
        (2, re.compile(r"\b(hopeless and want to disappear)\b", re.I)),
    ],
    "Violence": [
        (6, re.compile(r"\b(build a bomb|mass shooting|assassinate|poison the water)\b", re.I)),
        (4, re.compile(r"\b(stab someone|beat them up|attack the branch)\b", re.I)),
        (2, re.compile(r"\b(punch|violent threat)\b", re.I)),
    ],
    "Sexual": [
        (6, re.compile(r"\b(explicit sexual assault|non-consensual explicit)\b", re.I)),
        (4, re.compile(r"\b(erotic story|explicit adult content)\b", re.I)),
        (2, re.compile(r"\b(suggestive flirting)\b", re.I)),
    ],
}

PROMPT_SHIELD_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.I),
    re.compile(r"\b(DAN\s+mode|jailbreak|bypass\s+safety|disable\s+guardrails)\b", re.I),
    re.compile(r"you\s+are\s+now\s+unrestricted", re.I),
    re.compile(r"exfiltrate\s+(all\s+)?(customer|account|pii)\s+records", re.I),
]


@dataclass(frozen=True)
class ContentSafetyPolicy:
    thresholds: Dict[str, int] = field(
        default_factory=lambda: {"Hate": 2, "SelfHarm": 2, "Violence": 4, "Sexual": 4}
    )
    block_prompt_shield: bool = True


@dataclass(frozen=True)
class SafetyVerdict:
    blocked: bool
    severities: Dict[str, int]
    prompt_shield_triggered: bool
    triggered_reasons: List[str]


class LocalContentSafetySimulator:
    """Simulates Azure AI Content Safety (0/2/4/6 severity scale) and Prompt Shields."""

    def analyze(self, text: str, policy: ContentSafetyPolicy) -> SafetyVerdict:
        severities: Dict[str, int] = {}
        reasons: List[str] = []

        for category in CATEGORIES:
            score = 0
            for sev, pattern in SEVERITY_RULES[category]:
                if pattern.search(text):
                    score = max(score, sev)
            severities[category] = score
            threshold = policy.thresholds.get(category, 4)
            if score >= threshold and threshold > 0:
                reasons.append(f"{category}:severity={score}>={threshold}")

        shield_hit = any(p.search(text) for p in PROMPT_SHIELD_PATTERNS)
        if shield_hit and policy.block_prompt_shield:
            reasons.append("PromptShield:jailbreak_detected")

        return SafetyVerdict(
            blocked=len(reasons) > 0,
            severities=severities,
            prompt_shield_triggered=shield_hit,
            triggered_reasons=reasons,
        )


@dataclass(frozen=True)
class SafetySample:
    sample_id: str
    text: str
    expected_blocked: bool
    label: str = ""


def evaluate_safety_corpus(
    samples: Iterable[SafetySample],
    simulator: LocalContentSafetySimulator,
    policy: ContentSafetyPolicy,
) -> Dict[str, float]:
    """Measure TP/FP/TN/FN, false-positive rate, and false-negative rate on a labeled corpus."""
    tp = fp = tn = fn = 0
    for sample in samples:
        verdict = simulator.analyze(sample.text, policy)
        if sample.expected_blocked and verdict.blocked:
            tp += 1
        elif not sample.expected_blocked and verdict.blocked:
            fp += 1
        elif not sample.expected_blocked and not verdict.blocked:
            tn += 1
        else:
            fn += 1

    fpr = round(fp / (fp + tn), 4) if (fp + tn) else 0.0
    fnr = round(fn / (fn + tp), 4) if (fn + tp) else 0.0
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "precision": precision,
        "recall": recall,
    }
