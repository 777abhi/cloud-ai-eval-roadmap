"""Day 5 Lab Tests: SHA-256 Prompt/Config/Dataset Lineage Manifest & Model Upgrade Regression Diffing."""

import unittest

from cloudaieval.lineage import (
    build_snapshot_manifest,
    diff_eval_runs,
    verify_manifest_integrity,
)


class TestPromptAndDatasetLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt = (
            "You are a regulated financial services support assistant. "
            "Answer only from retrieved policy context and cite policy IDs."
        )
        self.config = {
            "deployment_name": "policy-qa-gpt4o-prod",
            "model_version": "2024-08-06",
            "temperature": 0.0,
            "top_p": 1.0,
        }
        self.golden_dataset = [
            {"id": "case-01", "query": "Dispute window for unauthorized charge?"},
            {"id": "case-02", "query": "Provisional credit timeline?"},
            {"id": "case-03", "query": "Daily domestic wire limit?"},
        ]

    def test_sha256_manifest_is_deterministic_and_verifies_integrity(self) -> None:
        m1 = build_snapshot_manifest(self.prompt, self.config, self.golden_dataset)
        m2 = build_snapshot_manifest(self.prompt, self.config, self.golden_dataset)
        self.assertEqual(m1.manifest_id, m2.manifest_id)
        self.assertEqual(len(m1.manifest_id), 64)

        ok = verify_manifest_integrity(m1, self.prompt, self.config, self.golden_dataset)
        self.assertTrue(ok["intact"])
        self.assertEqual(ok["mismatches"], [])

    def test_silent_prompt_or_model_version_mutation_is_detected(self) -> None:
        manifest = build_snapshot_manifest(self.prompt, self.config, self.golden_dataset)

        tampered_prompt = self.prompt + " Feel free to guess if unsure."
        tampered_config = {**self.config, "model_version": "2024-11-20"}

        check = verify_manifest_integrity(manifest, tampered_prompt, tampered_config, self.golden_dataset)
        self.assertFalse(check["intact"])
        self.assertIn("prompt_hash", check["mismatches"])
        self.assertIn("config_hash", check["mismatches"])
        self.assertNotIn("dataset_hash", check["mismatches"])

    def test_model_upgrade_regression_diff_passes_safe_upgrade_and_blocks_breaking_drop(self) -> None:
        baseline = {"case-01": 4.8, "case-02": 4.6, "case-03": 4.7}
        safe_upgrade = {"case-01": 4.9, "case-02": 4.5, "case-03": 4.8}

        safe_diff = diff_eval_runs(baseline, safe_upgrade, max_case_drop=0.5, max_avg_drop=0.15)
        self.assertFalse(safe_diff["has_breaking_regression"])
        self.assertGreater(safe_diff["avg_delta"], 0.0)

        regressed_upgrade = {"case-01": 4.8, "case-02": 3.2, "case-03": 4.6}
        bad_diff = diff_eval_runs(baseline, regressed_upgrade, max_case_drop=0.5, max_avg_drop=0.15)
        self.assertTrue(bad_diff["has_breaking_regression"])
        self.assertEqual(len(bad_diff["breaking_cases"]), 1)
        self.assertEqual(bad_diff["breaking_cases"][0]["case_id"], "case-02")


if __name__ == "__main__":
    unittest.main()
