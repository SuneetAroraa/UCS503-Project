"""
tests/test_benchmark_eval.py

Comprehensive unit tests for the 60-paragraph benchmark harness (Phase 4):
1. Dataset schema and integrity verification (all 60 paragraphs, 5 categories).
2. load_corpus filtering, limiting, and error handling.
3. calculate_benchmark_metrics mathematical accuracy (pass rates, grade reductions, domain breakdown).
4. Edge case handling (empty lists, 0% pass rate, mixed scenarios).
5. ASCII report formatting.
6. CSV and JSON export integrity.
7. evaluate_paragraph rule engine and hybrid engine mock integration.
8. Full 60-paragraph benchmark verification (pass rate >= 90.0%, average grade reduction >= 5.0).
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure code/python and root are discoverable
_root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_code_dir = os.path.join(_root_dir, "code", "python")
if _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

import benchmark_eval
from benchmark_eval import (
    load_corpus,
    evaluate_paragraph,
    calculate_benchmark_metrics,
    format_ascii_report,
    export_csv,
    run_benchmark,
    calculate_readability,
    build_parser,
    clean_text,
    check_meaning_preservation,
    TARGET_PASS_RATE,
)


class TestBenchmarkCorpusSchema(unittest.TestCase):
    """Validates the structure, taxonomy, and integrity of benchmark/corpus.json."""

    def setUp(self):
        self.corpus_path = os.path.join(_root_dir, "benchmark", "corpus.json")

    def test_corpus_file_exists_and_is_valid_json(self):
        self.assertTrue(os.path.isfile(self.corpus_path), f"Corpus not found at {self.corpus_path}")
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 60, "Corpus must contain exactly 60 paragraphs")

    def test_category_distribution_is_balanced(self):
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        expected_categories = {"academic", "healthcare", "wikipedia", "news", "legal"}
        category_counts = {}
        for item in data:
            cat = item.get("source_type")
            category_counts[cat] = category_counts.get(cat, 0) + 1

        self.assertEqual(set(category_counts.keys()), expected_categories)
        for cat in expected_categories:
            self.assertEqual(
                category_counts[cat],
                12,
                f"Category '{cat}' must have exactly 12 paragraphs, found {category_counts[cat]}",
            )

    def test_paragraph_schema_and_types(self):
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        seen_ids = set()
        for idx, item in enumerate(data):
            # Required fields
            for key in ("id", "domain", "source_type", "title", "text", "baseline_grade"):
                self.assertIn(key, item, f"Item #{idx} missing required key '{key}'")

            # Unique ID
            item_id = item["id"]
            self.assertNotIn(item_id, seen_ids, f"Duplicate ID: {item_id}")
            seen_ids.add(item_id)

            # ID category prefix
            self.assertTrue(
                any(item_id.startswith(p) for p in ("ACAD-", "HEALTH-", "WIKI-", "NEWS-", "LEGAL-")),
                f"Invalid ID prefix: {item_id}",
            )

            # Non-empty strings
            self.assertIsInstance(item["domain"], str)
            self.assertTrue(len(item["domain"].strip()) > 0)
            self.assertIsInstance(item["title"], str)
            self.assertTrue(len(item["title"].strip()) > 0)
            self.assertIsInstance(item["text"], str)

            # Text complexity
            words = item["text"].split()
            self.assertGreaterEqual(
                len(words),
                15,
                f"Paragraph {item_id} has only {len(words)} words; must be a substantive paragraph",
            )

            # Baseline grade
            self.assertIsInstance(item["baseline_grade"], (int, float))
            self.assertGreaterEqual(
                item["baseline_grade"],
                14.0,
                f"Paragraph {item_id} baseline grade ({item['baseline_grade']}) is below 14.0",
            )


class TestLoadCorpusFunction(unittest.TestCase):
    """Tests corpus loading, filtering, and limit features."""

    def setUp(self):
        self.corpus_path = os.path.join(_root_dir, "benchmark", "corpus.json")

    def test_load_all(self):
        corpus = load_corpus(self.corpus_path)
        self.assertEqual(len(corpus), 60)

    def test_load_with_limit(self):
        corpus = load_corpus(self.corpus_path, limit=5)
        self.assertEqual(len(corpus), 5)
        self.assertEqual(corpus[0]["id"], "ACAD-01")
        self.assertEqual(corpus[4]["id"], "ACAD-05")

    def test_load_with_domain_filter_source_type(self):
        corpus = load_corpus(self.corpus_path, domain_filter="healthcare")
        self.assertEqual(len(corpus), 12)
        for item in corpus:
            self.assertEqual(item["source_type"], "healthcare")

    def test_load_with_domain_filter_substring(self):
        corpus = load_corpus(self.corpus_path, domain_filter="Quantum")
        self.assertGreaterEqual(len(corpus), 1)
        for item in corpus:
            self.assertTrue(
                "quantum" in item["domain"].lower() or "quantum" in item["source_type"].lower()
            )

    def test_load_with_nonexistent_filter_returns_empty(self):
        corpus = load_corpus(self.corpus_path, domain_filter="xyznonexistent123")
        self.assertEqual(len(corpus), 0)

    def test_load_missing_file_raises_filenotfound(self):
        with self.assertRaises(FileNotFoundError):
            load_corpus("missing_corpus_file.json")


class TestBenchmarkMetricsCalculations(unittest.TestCase):
    """Tests the math and edge cases in calculate_benchmark_metrics."""

    def test_empty_results_returns_zeroes_safely(self):
        metrics = calculate_benchmark_metrics([])
        self.assertEqual(metrics["total"], 0)
        self.assertEqual(metrics["passed"], 0)
        self.assertEqual(metrics["pass_rate"], 0.0)
        self.assertFalse(metrics["target_met"])
        self.assertEqual(metrics["avg_grade_reduction"], 0.0)
        self.assertEqual(metrics["avg_flesch_gain"], 0.0)
        self.assertEqual(metrics["meaning_preservation_rate"], 0.0)
        self.assertEqual(metrics["domain_breakdown"], {})

    def test_all_passed_scenario(self):
        sample_results = [
            {
                "passed": True,
                "baseline_grade": 20.0,
                "simplified_grade": 10.0,
                "grade_reduction": 10.0,
                "baseline_flesch": -10.0,
                "simplified_flesch": 40.0,
                "flesch_gain": 50.0,
                "meaning_preserved": True,
                "source_type": "academic",
            },
            {
                "passed": True,
                "baseline_grade": 22.0,
                "simplified_grade": 12.0,
                "grade_reduction": 10.0,
                "baseline_flesch": -20.0,
                "simplified_flesch": 30.0,
                "flesch_gain": 50.0,
                "meaning_preserved": True,
                "source_type": "academic",
            },
        ]
        metrics = calculate_benchmark_metrics(sample_results)
        self.assertEqual(metrics["total"], 2)
        self.assertEqual(metrics["passed"], 2)
        self.assertEqual(metrics["failed"], 0)
        self.assertEqual(metrics["pass_rate"], 100.0)
        self.assertTrue(metrics["target_met"])
        self.assertEqual(metrics["avg_grade_reduction"], 10.0)
        self.assertEqual(metrics["avg_flesch_gain"], 50.0)
        self.assertEqual(metrics["meaning_preservation_rate"], 100.0)

    def test_mixed_pass_rate_target_boundary(self):
        # 9 PASS, 1 FAIL = 90.0% -> target_met = True
        mixed_90 = [
            {
                "passed": True,
                "baseline_grade": 20.0,
                "simplified_grade": 12.0,
                "grade_reduction": 8.0,
                "baseline_flesch": 0.0,
                "simplified_flesch": 30.0,
                "flesch_gain": 30.0,
                "meaning_preserved": True,
                "source_type": "news",
            }
            for _ in range(9)
        ] + [
            {
                "passed": False,
                "baseline_grade": 20.0,
                "simplified_grade": 22.0,
                "grade_reduction": -2.0,
                "baseline_flesch": 30.0,
                "simplified_flesch": 20.0,
                "flesch_gain": -10.0,
                "meaning_preserved": False,
                "source_type": "news",
            }
        ]
        m90 = calculate_benchmark_metrics(mixed_90)
        self.assertEqual(m90["total"], 10)
        self.assertEqual(m90["passed"], 9)
        self.assertEqual(m90["failed"], 1)
        self.assertEqual(m90["pass_rate"], 90.0)
        self.assertTrue(m90["target_met"])

        # 8 PASS, 2 FAIL = 80.0% -> target_met = False
        mixed_80 = [
            {
                "passed": True,
                "baseline_grade": 20.0,
                "simplified_grade": 12.0,
                "grade_reduction": 8.0,
                "baseline_flesch": 0.0,
                "simplified_flesch": 30.0,
                "flesch_gain": 30.0,
                "meaning_preserved": True,
                "source_type": "news",
            }
            for _ in range(8)
        ] + [
            {
                "passed": False,
                "baseline_grade": 20.0,
                "simplified_grade": 21.0,
                "grade_reduction": -1.0,
                "baseline_flesch": 20.0,
                "simplified_flesch": 15.0,
                "flesch_gain": -5.0,
                "meaning_preserved": True,
                "source_type": "news",
            }
            for _ in range(2)
        ]
        m80 = calculate_benchmark_metrics(mixed_80)
        self.assertEqual(m80["pass_rate"], 80.0)
        self.assertFalse(m80["target_met"])

    def test_domain_breakdown_math(self):
        sample_results = [
            {
                "passed": True,
                "baseline_grade": 25.0,
                "simplified_grade": 15.0,
                "grade_reduction": 10.0,
                "baseline_flesch": -30.0,
                "simplified_flesch": 20.0,
                "flesch_gain": 50.0,
                "meaning_preserved": True,
                "source_type": "academic",
            },
            {
                "passed": False,
                "baseline_grade": 20.0,
                "simplified_grade": 21.0,
                "grade_reduction": -1.0,
                "baseline_flesch": 10.0,
                "simplified_flesch": 5.0,
                "flesch_gain": -5.0,
                "meaning_preserved": True,
                "source_type": "legal",
            },
        ]
        metrics = calculate_benchmark_metrics(sample_results)
        db = metrics["domain_breakdown"]
        self.assertIn("academic", db)
        self.assertIn("legal", db)

        self.assertEqual(db["academic"]["total"], 1)
        self.assertEqual(db["academic"]["passed"], 1)
        self.assertEqual(db["academic"]["pass_rate"], 100.0)
        self.assertEqual(db["academic"]["avg_grade_reduction"], 10.0)

        self.assertEqual(db["legal"]["total"], 1)
        self.assertEqual(db["legal"]["passed"], 0)
        self.assertEqual(db["legal"]["pass_rate"], 0.0)
        self.assertEqual(db["legal"]["avg_grade_reduction"], -1.0)


class TestAsciiReportAndExport(unittest.TestCase):
    """Tests the rendering of reports and file exports."""

    def test_ascii_report_contains_all_key_sections(self):
        sample_results = [
            {
                "id": "TEST-01",
                "domain": "Test Domain",
                "source_type": "academic",
                "status": "PASS",
                "passed": True,
                "baseline_grade": 25.0,
                "simplified_grade": 12.0,
                "grade_reduction": 13.0,
                "baseline_flesch": -40.0,
                "simplified_flesch": 45.0,
                "flesch_gain": 85.0,
                "meaning_preserved": True,
            }
        ]
        metrics = calculate_benchmark_metrics(sample_results)
        report = format_ascii_report(metrics, sample_results, mode="rules", provider="offline")

        self.assertIn("BENCHMARK READABILITY EVALUATION REPORT", report)
        self.assertIn("DOMAIN PERFORMANCE BREAKDOWN", report)
        self.assertIn("TEST-01", report)
        self.assertIn("Overall Pass Rate: 100.0%", report)
        self.assertIn("Target Met (>= 90.0%): YES [PASS]", report)

    def test_csv_export_creates_valid_file(self):
        sample_results = [
            {
                "id": "ACAD-01",
                "source_type": "academic",
                "domain": "Distributed Systems",
                "title": "Consensus",
                "mode": "rules",
                "status": "PASS",
                "passed": True,
                "baseline_grade": 26.5,
                "simplified_grade": 9.8,
                "grade_reduction": 16.7,
                "baseline_flesch": -45.2,
                "simplified_flesch": 49.0,
                "flesch_gain": 94.2,
                "meaning_preserved": True,
                "fallback_used": False,
            }
        ]
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
            temp_csv = tf.name

        try:
            export_csv(sample_results, temp_csv)
            self.assertTrue(os.path.isfile(temp_csv))
            with open(temp_csv, "r", encoding="utf-8") as f:
                lines = f.readlines()
            self.assertGreaterEqual(len(lines), 2)
            self.assertIn("id,source_type,domain", lines[0])
            self.assertIn("ACAD-01,academic,Distributed Systems", lines[1])
        finally:
            if os.path.exists(temp_csv):
                os.remove(temp_csv)


class TestParagraphEvaluation(unittest.TestCase):
    """Tests evaluate_paragraph in rules mode and with mocked LLM hybrid mode."""

    def test_evaluate_paragraph_rules_mode(self):
        item = {
            "id": "SAMPLE-01",
            "domain": "Computer Science",
            "source_type": "academic",
            "title": "Evaluation",
            "text": (
                "The engineering department utilized substantial computational resources in order to "
                "facilitate the evaluation of the distributed system; subsequently, the methodology demonstrated "
                "significant performance improvements across all network nodes."
            ),
        }
        res = evaluate_paragraph(item, mode="rules")

        self.assertEqual(res["id"], "SAMPLE-01")
        self.assertEqual(res["mode"], "rules")
        self.assertEqual(res["status"], "PASS")
        self.assertTrue(res["passed"])
        self.assertGreater(res["flesch_gain"], 0)
        self.assertGreater(res["grade_reduction"], 5.0)
        self.assertTrue(res["meaning_preserved"])
        self.assertFalse(res["fallback_used"])

    @patch("benchmark_eval.simplify_hybrid")
    def test_evaluate_paragraph_hybrid_mode_mocked(self, mock_hybrid):
        simp_text = "The team used computing power to test the system. The new method showed big gains."
        simp_metrics = calculate_readability(simp_text)
        mock_hybrid.return_value = {
            "simplified_text": simp_text,
            "simplified_readability": simp_metrics,
            "meaning_check": {"passed": True, "issues": []},
            "fallback_used": False,
            "fallback_reason": None,
        }

        item = {
            "id": "HYB-01",
            "domain": "AI",
            "source_type": "academic",
            "title": "Mock Test",
            "text": "The engineering department utilized substantial computational resources in order to facilitate the evaluation.",
        }

        res = evaluate_paragraph(item, mode="hybrid", provider="groq")
        self.assertTrue(res["passed"])
        self.assertEqual(res["status"], "PASS")
        self.assertTrue(res["meaning_preserved"])
        self.assertFalse(res["fallback_used"])
        mock_hybrid.assert_called_once()

    @patch("benchmark_eval.simplify_with_llm")
    def test_evaluate_paragraph_llm_mode_normalizes_default_model_to_none(self, mock_llm):
        mock_llm.return_value = "The team used big computers to help test the system."
        item = {
            "id": "LLM-01",
            "domain": "AI",
            "source_type": "academic",
            "title": "Model Normalization",
            "text": "The engineering department utilized substantial computational resources in order to facilitate evaluation.",
        }
        for raw_model in ("default", " DEFAULT ", "", "   ", None):
            mock_llm.reset_mock()
            evaluate_paragraph(item, mode="llm", provider="groq", model=raw_model)
            self.assertIsNone(mock_llm.call_args.kwargs["model"])


class TestCliArgumentParsing(unittest.TestCase):
    """Verifies CLI flag parsing for all supported harness options."""

    def setUp(self):
        self.parser = build_parser()

    def test_default_arguments(self):
        args = self.parser.parse_args([])
        self.assertEqual(args.mode, "all")
        self.assertEqual(args.provider, "auto")
        self.assertEqual(args.dataset, "benchmark/corpus.json")
        self.assertEqual(args.output, "benchmark/benchmark_results.json")
        self.assertIsNone(args.csv)
        self.assertIsNone(args.limit)
        self.assertIsNone(args.domain)

    def test_custom_flags(self):
        args = self.parser.parse_args([
            "--mode", "rules",
            "--provider", "groq",
            "--dataset", "custom_corpus.json",
            "--output", "custom_out.json",
            "--csv", "custom_out.csv",
            "--limit", "10",
            "--domain", "healthcare",
        ])
        self.assertEqual(args.mode, "rules")
        self.assertEqual(args.provider, "groq")
        self.assertEqual(args.dataset, "custom_corpus.json")
        self.assertEqual(args.output, "custom_out.json")
        self.assertEqual(args.csv, "custom_out.csv")
        self.assertEqual(args.limit, 10)
        self.assertEqual(args.domain, "healthcare")


class TestCorpusBaselineConsistency(unittest.TestCase):
    """Verifies that all 60 paragraphs in corpus.json have baselines matching clean_text."""

    def test_all_baseline_metrics_match_clean_text(self):
        corpus_path = os.path.join(_root_dir, "benchmark", "corpus.json")
        corpus = load_corpus(corpus_path)
        self.assertEqual(len(corpus), 60)

        for p in corpus:
            clean = clean_text(p["text"])
            m = calculate_readability(clean)
            expected_grade = round(m["flesch_kincaid_grade"], 1)
            expected_flesch = round(m["flesch_reading_ease"], 2)

            stored_grade = round(p["baseline_grade"], 1)
            stored_flesch = round(p.get("baseline_flesch", expected_flesch), 2)

            self.assertAlmostEqual(
                stored_grade,
                expected_grade,
                delta=0.2,
                msg=f"Grade mismatch in {p['id']}: stored {stored_grade} vs calculated {expected_grade}",
            )
            self.assertAlmostEqual(
                stored_flesch,
                expected_flesch,
                delta=1.0,
                msg=f"Flesch mismatch in {p['id']}: stored {stored_flesch} vs calculated {expected_flesch}",
            )


class TestRobustnessAndEdgeCases(unittest.TestCase):
    """Tests error resilience, report formatting with negative values, and empty runs."""

    @patch("benchmark_eval.simplify_with_llm")
    def test_evaluate_paragraph_llm_mode_graceful_error_handling(self, mock_llm):
        mock_llm.side_effect = RuntimeError("Mock remote API network timeout")
        item = {
            "id": "ERR-01",
            "domain": "AI",
            "source_type": "academic",
            "title": "Error Test",
            "text": "The engineering department utilized computational resources to evaluate systems.",
        }

        res = evaluate_paragraph(item, mode="llm", provider="groq")
        self.assertEqual(res["id"], "ERR-01")
        self.assertEqual(res["status"], "FAIL")
        self.assertFalse(res["passed"])
        self.assertTrue(res["fallback_used"])
        self.assertIn("Mock remote API network timeout", res["fallback_reason"])
        self.assertFalse(res["meaning_preserved"])

    def test_ascii_report_negative_deltas_formatting(self):
        sample_results = [
            {
                "id": "NEG-01",
                "domain": "Negative Delta Test",
                "source_type": "news",
                "status": "FAIL",
                "passed": False,
                "baseline_grade": 10.0,
                "simplified_grade": 12.0,
                "delta_grade": 2.0,
                "grade_reduction": -2.0,
                "baseline_flesch": 50.0,
                "simplified_flesch": 45.0,
                "delta_flesch": -5.0,
                "flesch_gain": -5.0,
                "meaning_preserved": True,
            }
        ]
        metrics = calculate_benchmark_metrics(sample_results)
        report = format_ascii_report(metrics, sample_results, mode="rules", provider="offline")

        # Verify no double minus signs or plus-minus combinations
        self.assertNotIn("(--", report)
        self.assertNotIn("+-", report)
        self.assertIn("10.0 -> 12.0 (+2.0)", report)
        self.assertIn("-2.0", report)
        self.assertIn("-5.0", report)

    def test_run_benchmark_empty_corpus(self):
        res = run_benchmark(
            dataset_path=os.path.join(_root_dir, "benchmark", "corpus.json"),
            mode="rules",
            domain_filter="completely_nonexistent_domain_xyz_123",
            output_path=None,
        )
        self.assertEqual(res["total_samples"], 0)
        self.assertFalse(res["summary"]["target_met"])
        self.assertEqual(res["summary"]["pass_rate"], 0.0)
        self.assertEqual(len(res["results"]), 0)

    def test_multi_citation_cleaning_and_meaning_preservation(self):
        raw_text = "The study was validated by several groups [1, 2] and later reproduced [3-5]."
        cleaned = clean_text(raw_text)
        self.assertNotIn("[1, 2]", cleaned)
        self.assertNotIn("[3-5]", cleaned)

        # Confirm meaning check does not treat masked citations as missing facts
        simplified = "The study was validated by several teams."
        mc = check_meaning_preservation(raw_text, simplified)
        self.assertTrue(mc["numbers_preserved"])
        self.assertEqual(mc["original_numbers"], [])


class TestFullCorpusBenchmarkExecution(unittest.TestCase):
    """
    Executes the offline rule-based benchmark across the full 60-paragraph corpus
    and verifies that the target (>= 90% pass rate) is achieved.
    """

    def test_full_offline_rules_benchmark_reaches_ninety_percent(self):
        corpus_path = os.path.join(_root_dir, "benchmark", "corpus.json")
        corpus = load_corpus(corpus_path)
        self.assertEqual(len(corpus), 60)

        results = [evaluate_paragraph(p, mode="rules") for p in corpus]
        metrics = calculate_benchmark_metrics(results)

        # Empirically verify target metrics
        self.assertGreaterEqual(
            metrics["pass_rate"],
            90.0,
            f"Pass rate must be >= 90.0%, achieved: {metrics['pass_rate']}%",
        )
        self.assertTrue(metrics["target_met"])
        self.assertGreaterEqual(
            metrics["avg_grade_reduction"],
            5.0,
            f"Average grade reduction should be >= 5.0, achieved: {metrics['avg_grade_reduction']}",
        )
        self.assertGreater(
            metrics["avg_flesch_gain"],
            20.0,
            f"Average Flesch gain should be positive and substantial, achieved: {metrics['avg_flesch_gain']}",
        )
        self.assertGreaterEqual(
            metrics["meaning_preservation_rate"],
            90.0,
            f"Meaning preservation rate should be >= 90.0%, achieved: {metrics['meaning_preservation_rate']}%",
        )


if __name__ == "__main__":
    unittest.main()
