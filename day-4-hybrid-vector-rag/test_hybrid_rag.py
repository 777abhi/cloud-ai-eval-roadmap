"""Day 4 Lab Tests: Hybrid BM25 + Cosine Vector Search (RRF), Recall@K / MRR / NDCG@K, Freshness & ACL Filtering."""

import unittest

from cloudaieval.rag import (
    DocumentChunk,
    HybridSearchIndex,
    check_index_freshness,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)


class TestHybridVectorRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 1_700_000_000
        # 4-D semantic space: [dispute/chargeback, claims/policy, wire/transfer, internal-audit]
        self.chunks = [
            DocumentChunk(
                doc_id="doc-dispute-sop",
                text="Standard operating procedure for billing disputes and unauthorized card chargebacks within 60 days.",
                embedding=(0.95, 0.15, 0.10, 0.05),
                allowed_roles=("support_agent", "compliance_auditor"),
                updated_at_epoch=self.now - 3600,
                department="disputes",
            ),
            DocumentChunk(
                doc_id="doc-provisional-credit",
                text="Provisional credit timeline for consumer billing disputes is 10 business days.",
                embedding=(0.90, 0.20, 0.05, 0.05),
                allowed_roles=("support_agent", "compliance_auditor"),
                updated_at_epoch=self.now - 7200,
                department="disputes",
            ),
            DocumentChunk(
                doc_id="doc-wire-limits",
                text="Domestic wire transfer daily limits and identity verification steps for retail accounts.",
                embedding=(0.10, 0.15, 0.95, 0.05),
                allowed_roles=("support_agent", "compliance_auditor"),
                updated_at_epoch=self.now - 1800,
                department="payments",
            ),
            DocumentChunk(
                doc_id="doc-restricted-underwriting",
                text="CONFIDENTIAL executive underwriting loss ratios and dispute fraud risk thresholds.",
                embedding=(0.98, 0.10, 0.05, 0.95),
                allowed_roles=("compliance_auditor",),
                updated_at_epoch=self.now - 1200,
                department="risk_executive",
            ),
        ]
        self.index = HybridSearchIndex(self.chunks)

    def test_hybrid_rrf_retrieves_relevant_docs_with_high_recall_mrr_ndcg(self) -> None:
        results = self.index.hybrid_search_rrf(
            query="billing disputes unauthorized chargebacks provisional credit",
            query_embedding=(0.94, 0.18, 0.05, 0.0),
            user_roles=("support_agent",),
            top_k=3,
        )
        retrieved_ids = [chunk.doc_id for chunk, _ in results]

        relevant = {"doc-dispute-sop", "doc-provisional-credit"}
        self.assertEqual(recall_at_k(retrieved_ids, relevant, k=2), 1.0)
        self.assertEqual(mean_reciprocal_rank([retrieved_ids], [relevant]), 1.0)
        ndcg = ndcg_at_k(retrieved_ids, {"doc-dispute-sop": 3, "doc-provisional-credit": 3, "doc-wire-limits": 0}, k=3)
        self.assertGreaterEqual(ndcg, 0.95)

    def test_acl_rbac_filtering_never_leaks_restricted_chunks(self) -> None:
        # Even though doc-restricted-underwriting has the highest vector similarity for disputes+audit,
        # support_agent MUST NEVER receive it.
        agent_results = self.index.hybrid_search_rrf(
            query="dispute fraud risk thresholds underwriting",
            query_embedding=(0.98, 0.10, 0.05, 0.95),
            user_roles=("support_agent",),
            top_k=5,
        )
        agent_doc_ids = [chunk.doc_id for chunk, _ in agent_results]
        self.assertNotIn("doc-restricted-underwriting", agent_doc_ids)

        # Compliance auditor IS authorized to see the restricted document
        auditor_results = self.index.hybrid_search_rrf(
            query="dispute fraud risk thresholds underwriting",
            query_embedding=(0.98, 0.10, 0.05, 0.95),
            user_roles=("compliance_auditor",),
            top_k=5,
        )
        auditor_doc_ids = [chunk.doc_id for chunk, _ in auditor_results]
        self.assertIn("doc-restricted-underwriting", auditor_doc_ids)

    def test_stale_index_freshness_sla_detection(self) -> None:
        fresh_report = check_index_freshness(self.chunks, now_epoch=self.now, max_age_seconds=86_400)
        self.assertTrue(fresh_report["fresh"])
        self.assertEqual(fresh_report["stale_doc_ids"], [])

        stale_chunk = DocumentChunk(
            doc_id="doc-legacy-fees",
            text="Outdated fee schedule from two years ago.",
            embedding=(0.2, 0.2, 0.2, 0.2),
            allowed_roles=("support_agent",),
            updated_at_epoch=self.now - 100_000,
        )
        stale_report = check_index_freshness(
            self.chunks + [stale_chunk], now_epoch=self.now, max_age_seconds=86_400
        )
        self.assertFalse(stale_report["fresh"])
        self.assertEqual(stale_report["stale_doc_ids"], ["doc-legacy-fees"])


if __name__ == "__main__":
    unittest.main()
