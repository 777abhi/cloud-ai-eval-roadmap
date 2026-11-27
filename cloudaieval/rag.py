"""Day 4: Hybrid Vector Search (BM25 + Dense Cosine + RRF), Retrieval Metrics, Freshness & ACL Filtering."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    text: str
    embedding: Tuple[float, ...]
    allowed_roles: Tuple[str, ...]
    updated_at_epoch: int
    department: str = "general"


def _terms(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Embeddings must be non-empty and of equal length")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridSearchIndex:
    """Offline BM25 + dense cosine hybrid index with Reciprocal Rank Fusion and ACL enforcement."""

    def __init__(self, chunks: Sequence[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_terms: Dict[str, List[str]] = {c.doc_id: _terms(c.text) for c in self.chunks}
        self._avg_len = (
            sum(len(t) for t in self._doc_terms.values()) / len(self.chunks) if self.chunks else 1.0
        )

    def _authorized_chunks(self, user_roles: Sequence[str]) -> List[DocumentChunk]:
        role_set = set(user_roles)
        return [c for c in self.chunks if role_set.intersection(c.allowed_roles)]

    def _bm25_scores(self, query: str, pool: Sequence[DocumentChunk]) -> List[Tuple[str, float]]:
        q_terms = _terms(query)
        n_docs = len(pool)
        if n_docs == 0:
            return []

        df: Dict[str, int] = {}
        for qt in set(q_terms):
            df[qt] = sum(1 for c in pool if qt in self._doc_terms[c.doc_id])

        scored: List[Tuple[str, float]] = []
        for c in pool:
            d_terms = self._doc_terms[c.doc_id]
            d_len = len(d_terms)
            score = 0.0
            for qt in q_terms:
                tf = d_terms.count(qt)
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (d_len / self._avg_len))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scored.append((c.doc_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _dense_scores(
        self, query_embedding: Sequence[float], pool: Sequence[DocumentChunk]
    ) -> List[Tuple[str, float]]:
        scored = [(c.doc_id, cosine_similarity(query_embedding, c.embedding)) for c in pool]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def hybrid_search_rrf(
        self,
        query: str,
        query_embedding: Sequence[float],
        user_roles: Sequence[str],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Execute ACL-filtered BM25 + dense vector search fused via Reciprocal Rank Fusion."""
        pool = self._authorized_chunks(user_roles)
        if not pool:
            return []

        bm25_ranked = self._bm25_scores(query, pool)
        dense_ranked = self._dense_scores(query_embedding, pool)

        rrf_scores: Dict[str, float] = {c.doc_id: 0.0 for c in pool}
        for rank, (doc_id, score) in enumerate(bm25_ranked, start=1):
            if score > 0:
                rrf_scores[doc_id] += 1.0 / (rrf_k + rank)
        for rank, (doc_id, _) in enumerate(dense_ranked, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)

        chunk_map = {c.doc_id: c for c in pool}
        ordered = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(chunk_map[doc_id], round(score, 6)) for doc_id, score in ordered]


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 1.0
    hits = len(set(retrieved_ids[:k]).intersection(relevant_ids))
    return round(hits / len(relevant_ids), 4)


def mean_reciprocal_rank(retrieved_lists: Iterable[Sequence[str]], relevant_sets: Iterable[Set[str]]) -> float:
    rrs: List[float] = []
    for retrieved, relevant in zip(retrieved_lists, relevant_sets):
        rr = 0.0
        for idx, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                rr = 1.0 / idx
                break
        rrs.append(rr)
    return round(sum(rrs) / len(rrs), 4) if rrs else 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevance_grades: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = relevance_grades.get(doc_id, 0)
        dcg += (2 ** rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def check_index_freshness(
    chunks: Sequence[DocumentChunk], now_epoch: int, max_age_seconds: int
) -> Dict[str, object]:
    stale_ids = [c.doc_id for c in chunks if (now_epoch - c.updated_at_epoch) > max_age_seconds]
    return {
        "fresh": len(stale_ids) == 0,
        "stale_doc_ids": stale_ids,
        "total_docs": len(chunks),
    }
