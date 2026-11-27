"""Day 5: Prompt, Config & Golden-Dataset Lineage with SHA-256 manifests and upgrade regression diffing."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from typing import Any, Dict, List, Sequence


def compute_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SnapshotManifest:
    manifest_id: str
    prompt_hash: str
    config_hash: str
    dataset_hash: str
    model_deployment: str
    model_version: str


def build_snapshot_manifest(
    system_prompt: str,
    model_config: Dict[str, Any],
    golden_dataset: Sequence[Dict[str, Any]],
) -> SnapshotManifest:
    """Create a content-addressed SHA-256 lineage manifest for an evaluation run."""
    prompt_hash = compute_sha256(system_prompt)
    config_hash = compute_sha256(model_config)
    dataset_hash = compute_sha256(list(golden_dataset))
    composite = compute_sha256({
        "prompt_hash": prompt_hash,
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
    })
    return SnapshotManifest(
        manifest_id=composite,
        prompt_hash=prompt_hash,
        config_hash=config_hash,
        dataset_hash=dataset_hash,
        model_deployment=str(model_config.get("deployment_name", "")),
        model_version=str(model_config.get("model_version", "")),
    )


def verify_manifest_integrity(
    manifest: SnapshotManifest,
    system_prompt: str,
    model_config: Dict[str, Any],
    golden_dataset: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify that current prompt, config, and dataset match the recorded SHA-256 manifest."""
    recomputed = build_snapshot_manifest(system_prompt, model_config, golden_dataset)
    mismatches: List[str] = []
    if recomputed.prompt_hash != manifest.prompt_hash:
        mismatches.append("prompt_hash")
    if recomputed.config_hash != manifest.config_hash:
        mismatches.append("config_hash")
    if recomputed.dataset_hash != manifest.dataset_hash:
        mismatches.append("dataset_hash")
    return {
        "intact": len(mismatches) == 0,
        "mismatches": mismatches,
        "expected_manifest_id": manifest.manifest_id,
        "actual_manifest_id": recomputed.manifest_id,
    }


def diff_eval_runs(
    baseline_scores: Dict[str, float],
    candidate_scores: Dict[str, float],
    max_case_drop: float = 0.5,
    max_avg_drop: float = 0.15,
) -> Dict[str, Any]:
    """Compare baseline vs candidate model version scores and flag breaking regressions."""
    shared_ids = sorted(set(baseline_scores.keys()) & set(candidate_scores.keys()))
    if not shared_ids:
        raise ValueError("No overlapping case IDs between baseline and candidate runs")

    per_case_deltas: Dict[str, float] = {}
    breaking_cases: List[Dict[str, Any]] = []

    for cid in shared_ids:
        delta = round(candidate_scores[cid] - baseline_scores[cid], 4)
        per_case_deltas[cid] = delta
        if delta < -max_case_drop:
            breaking_cases.append({
                "case_id": cid,
                "baseline": baseline_scores[cid],
                "candidate": candidate_scores[cid],
                "delta": delta,
            })

    baseline_avg = round(sum(baseline_scores[c] for c in shared_ids) / len(shared_ids), 4)
    candidate_avg = round(sum(candidate_scores[c] for c in shared_ids) / len(shared_ids), 4)
    avg_delta = round(candidate_avg - baseline_avg, 4)

    has_breaking_regression = len(breaking_cases) > 0 or (avg_delta < -max_avg_drop)

    return {
        "baseline_avg": baseline_avg,
        "candidate_avg": candidate_avg,
        "avg_delta": avg_delta,
        "per_case_deltas": per_case_deltas,
        "breaking_cases": breaking_cases,
        "has_breaking_regression": has_breaking_regression,
    }


def manifest_to_dict(manifest: SnapshotManifest) -> Dict[str, Any]:
    return asdict(manifest)
