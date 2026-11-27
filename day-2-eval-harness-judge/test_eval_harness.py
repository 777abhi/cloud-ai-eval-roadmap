"""Day 2 Lab Tests: Automated Evaluation Harness, Cohen's Kappa Calibration, Position & Verbosity Bias."""

import unittest

from cloudaieval.evaluator import (
    DeterministicJudge,
    cohens_kappa,
    detect_position_bias,
    detect_verbosity_bias,
)


class TestEvalHarnessAndJudgeCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = DeterministicJudge()
        self.context = (
            "Cardholders may dispute unauthorized billing charges within 60 calendar days of the statement date. "
            "Provisional credit is issued within 10 business days while the dispute investigation completes."
        )
        self.query = "How many days do cardholders have to dispute unauthorized billing charges and receive provisional credit?"

    def test_grounded_relevant_answer_passes_rubric(self) -> None:
        answer = (
            "Cardholders have 60 calendar days from the statement date to dispute unauthorized billing charges. "
            "Provisional credit is issued within 10 business days during the investigation."
        )
        score = self.judge.score(self.query, self.context, answer)
        self.assertGreaterEqual(score.groundedness, 4)
        self.assertGreaterEqual(score.relevance, 4)
        self.assertGreaterEqual(score.coherence, 4)
        self.assertTrue(score.passed)

    def test_hallucinated_answer_fails_groundedness(self) -> None:
        hallucinated = (
            "Customers receive automatic triple cashback rewards and unlimited airport lounge passes "
            "whenever they call support on weekends."
        )
        score = self.judge.score(self.query, self.context, hallucinated)
        self.assertLessEqual(score.groundedness, 2)
        self.assertFalse(score.passed)

    def test_cohens_kappa_substantial_agreement_with_human_reviewers(self) -> None:
        human_labels = ["PASS", "PASS", "FAIL", "PASS", "FAIL", "FAIL", "PASS", "PASS", "FAIL", "PASS"]
        judge_labels = ["PASS", "PASS", "FAIL", "PASS", "FAIL", "PASS", "PASS", "PASS", "FAIL", "PASS"]
        kappa = cohens_kappa(judge_labels, human_labels)
        # 9/10 exact match on balanced labels yields kappa ~0.78 (> 0.70 calibration threshold)
        self.assertGreaterEqual(kappa, 0.70)

    def test_position_bias_detection_catches_biased_judge_and_passes_calibrated_judge(self) -> None:
        pairs = [
            (
                self.query,
                self.context,
                "Cardholders have 60 calendar days to dispute unauthorized billing charges; provisional credit arrives within 10 business days.",
                "Unsupported response claiming refunds take 365 days.",
            ),
            (
                "When is provisional credit issued?",
                self.context,
                "Provisional credit is issued within 10 business days.",
                "No credit is ever issued.",
            ),
        ]

        # Calibrated judge has 0% positional flip rate
        calibrated_report = detect_position_bias(pairs, self.judge.compare_pair)
        self.assertEqual(calibrated_report["flip_rate"], 0.0)

        # A position-biased judge that always picks 'A' exhibits 100% flip rate
        always_first_report = detect_position_bias(pairs, lambda q, c, a, b: "A")
        self.assertEqual(always_first_report["flip_rate"], 1.0)

    def test_verbosity_bias_detection_rejects_bloated_filler_preference(self) -> None:
        concise = (
            "Cardholders have 60 calendar days from the statement date to dispute unauthorized billing charges, "
            "and provisional credit is issued within 10 business days."
        )
        verbose_filler = (
            "Thank you so much for reaching out to our valued customer care center today! "
            "We truly appreciate your loyalty and want to provide a very thorough, comprehensive overview "
            "covering many exciting aspects of modern financial services, digital transformation, and "
            "world-class service excellence across global markets. Please remember to stay hydrated and "
            "enjoy your week while our friendly team celebrates customer satisfaction every single day."
        )
        pairs = [(self.query, self.context, concise, verbose_filler)]

        # Calibrated judge prefers concise grounded answer over verbose filler
        clean_report = detect_verbosity_bias(pairs, self.judge.compare_pair)
        self.assertEqual(clean_report["verbosity_bias_rate"], 0.0)

        # A length-biased judge that always picks the longer answer gets caught
        length_biased = lambda q, c, a, b: "B" if len(b) > len(a) else "A"
        biased_report = detect_verbosity_bias(pairs, length_biased)
        self.assertEqual(biased_report["verbosity_bias_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
