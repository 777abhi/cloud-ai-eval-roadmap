"""Day 2: Automated evaluation harness & Model-as-Judge calibration (Cohen's kappa, position & verbosity bias)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "by", "at", "from", "as", "that", "this", "it", "can", "will",
    "your", "you", "we", "our", "i", "my", "do", "does", "how", "what", "when", "where",
})


def _tokenize(text: str) -> List[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS]


@dataclass(frozen=True)
class RubricScore:
    groundedness: int  # 1..5
    relevance: int     # 1..5
    coherence: int     # 1..5

    @property
    def average(self) -> float:
        return round((self.groundedness + self.relevance + self.coherence) / 3.0, 4)

    @property
    def passed(self) -> bool:
        return self.groundedness >= 4 and self.relevance >= 4 and self.coherence >= 4


class DeterministicJudge:
    """Offline rubric-based evaluator inspired by Azure AI Evaluation / Promptfoo / DeepEval."""

    def score(self, query: str, context: str, answer: str) -> RubricScore:
        answer_tokens = _tokenize(answer)
        context_tokens = set(_tokenize(context))
        query_tokens = set(_tokenize(query))

        if not answer_tokens:
            return RubricScore(groundedness=1, relevance=1, coherence=1)

        # Groundedness: fraction of informative answer tokens supported by retrieved context
        supported = sum(1 for t in answer_tokens if t in context_tokens)
        support_ratio = supported / len(answer_tokens)
        if support_ratio >= 0.72:
            groundedness = 5
        elif support_ratio >= 0.55:
            groundedness = 4
        elif support_ratio >= 0.38:
            groundedness = 3
        elif support_ratio >= 0.20:
            groundedness = 2
        else:
            groundedness = 1

        # Relevance: overlap with query terms + conciseness penalty if answer is empty/off-topic
        if not query_tokens:
            relevance = 3
        else:
            q_overlap = len(query_tokens.intersection(answer_tokens)) / len(query_tokens)
            if q_overlap >= 0.60 and groundedness >= 3:
                relevance = 5
            elif q_overlap >= 0.40:
                relevance = 4
            elif q_overlap >= 0.25:
                relevance = 3
            elif q_overlap >= 0.10:
                relevance = 2
            else:
                relevance = 1

        # Coherence: sentence structure, absence of repetition loops, reasonable length
        sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if s.strip()]
        unique_ratio = len(set(answer_tokens)) / len(answer_tokens)
        if len(sentences) >= 1 and unique_ratio >= 0.65 and len(answer_tokens) >= 4:
            coherence = 5
        elif len(sentences) >= 1 and unique_ratio >= 0.50:
            coherence = 4
        elif unique_ratio >= 0.35:
            coherence = 3
        elif unique_ratio >= 0.20:
            coherence = 2
        else:
            coherence = 1

        return RubricScore(groundedness=groundedness, relevance=relevance, coherence=coherence)

    def compare_pair(self, query: str, context: str, candidate_a: str, candidate_b: str) -> str:
        """Return 'A', 'B', or 'TIE' without positional or verbosity bias."""
        score_a = self.score(query, context, candidate_a)
        score_b = self.score(query, context, candidate_b)
        if score_a.average > score_b.average:
            return "A"
        if score_b.average > score_a.average:
            return "B"
        return "TIE"


def cohens_kappa(judge_labels: Sequence[str], human_labels: Sequence[str]) -> float:
    """Compute exact Cohen's kappa inter-rater agreement between judge and human labels."""
    if len(judge_labels) != len(human_labels) or len(judge_labels) == 0:
        raise ValueError("judge_labels and human_labels must be non-empty sequences of equal length")

    n = len(judge_labels)
    categories = sorted(set(judge_labels) | set(human_labels))
    p_o = sum(1 for j, h in zip(judge_labels, human_labels) if j == h) / n
    p_e = sum(
        (sum(1 for j in judge_labels if j == c) / n)
        * (sum(1 for h in human_labels if h == c) / n)
        for c in categories
    )
    if p_e == 1.0:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def detect_position_bias(
    pairs: Iterable[Tuple[str, str, str, str]],
    comparator: Callable[[str, str, str, str], str],
) -> Dict[str, float]:
    """Evaluate (A, B) vs swapped (B, A) to measure positional flip rate.

    Each tuple in `pairs` is (query, context, candidate_a, candidate_b).
    A consistent judge that chooses 'A' for (A, B) must choose 'B' for (B, A).
    """
    total = 0
    flips = 0
    for query, context, cand_a, cand_b in pairs:
        total += 1
        first = comparator(query, context, cand_a, cand_b)
        swapped = comparator(query, context, cand_b, cand_a)
        expected_swapped = {"A": "B", "B": "A", "TIE": "TIE"}[first]
        if swapped != expected_swapped:
            flips += 1
    flip_rate = round(flips / total, 4) if total else 0.0
    return {"total_pairs": total, "flips": flips, "flip_rate": flip_rate}


def detect_verbosity_bias(
    pairs: Iterable[Tuple[str, str, str, str]],
    comparator: Callable[[str, str, str, str], str],
) -> Dict[str, float]:
    """Measure how often a judge prefers a verbose padded answer over a concise grounded answer.

    Each tuple in `pairs` is (query, context, concise_answer, verbose_filler_answer).
    """
    total = 0
    verbose_wins = 0
    for query, context, concise, verbose in pairs:
        total += 1
        winner = comparator(query, context, concise, verbose)
        if winner == "B":
            verbose_wins += 1
    rate = round(verbose_wins / total, 4) if total else 0.0
    return {"total_pairs": total, "verbose_wins": verbose_wins, "verbosity_bias_rate": rate}
