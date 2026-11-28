"""
tests/test_api.py - Unit and Integration Tests for Readable FastAPI Backend (Phase 5)

Covers:
1. GET /health endpoint (status, provider)
2. GET /benchmark/summary (60-paragraph metrics, domain breakdown, pass rate >= 90%)
3. POST /simplify endpoint with 'rules', 'hybrid', 'llm'
4. Full response schema verification for POST /simplify
5. Input validation (empty string, whitespace-only, missing field -> 422)
6. Invalid mode rejection (422)
7. POST /simplify/batch endpoint:
   - Batch text processing
   - DOM token preservation ([[R1X]], [[R2X]])
   - Statistics aggregation (processed, changed, unchanged, skipped, kept, fallback)
   - LLM failure fallback to rules
   - Meaning check rejection fallback to rules
   - DOM token dropped by LLM fallback to rules
8. CORS middleware headers
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Ensure code/python is in sys.path
_root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_code_dir = os.path.join(_root_dir, "code", "python")
if _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)

from fastapi.testclient import TestClient
from api import app, DOM_TOKEN_PATTERN


class TestReadableAPI(unittest.TestCase):
    """Test suite for the Readable REST API."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        """GET /health returns 200, status 'ok', and active provider."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("provider", data)
        self.assertIn("version", data)

    def test_benchmark_summary_endpoint(self):
        """GET /benchmark/summary returns Phase 4 60-paragraph metrics."""
        response = self.client.get("/benchmark/summary")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["total_samples"], 60)
        summary = data["summary"]
        self.assertIn("pass_rate", summary)
        self.assertGreaterEqual(summary["pass_rate"], 90.0)
        self.assertTrue(summary["target_met"])
        self.assertIn("domain_breakdown", summary)
        self.assertIn("avg_grade_reduction", summary)
        self.assertIn("avg_flesch_gain", summary)

    def test_simplify_rules_mode_full_schema(self):
        """POST /simplify in rules mode returns full required response schema."""
        payload = {
            "text": "The organization utilized substantial computational resources in order to facilitate data retrieval operations.",
            "mode": "rules",
        }
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Check all required keys according to task specifications
        required_keys = [
            "processed",
            "simplified_text",
            "original_readability",
            "simplified_readability",
            "comparison",
            "summary",
            "rule_based_text",
            "rule_based_readability",
            "rule_based_comparison",
            "rule_based_summary",
            "llm_text",
            "llm_readability",
            "llm_comparison",
            "llm_summary",
            "meaning_check",
            "rule_vs_llm",
            "evaluation_table",
        ]
        for key in required_keys:
            self.assertIn(key, data, f"Missing required response key: '{key}'")

        # Verify output content
        self.assertTrue(len(data["simplified_text"]) > 0)
        self.assertTrue(len(data["rule_based_text"]) > 0)
        self.assertIsInstance(data["evaluation_table"], list)
        self.assertGreater(len(data["evaluation_table"]), 0)

        # In rules mode, rule_based_readability and summary must be present
        self.assertIsNotNone(data["rule_based_readability"])
        self.assertIsNotNone(data["rule_based_summary"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_hybrid_mode(self, mock_llm):
        """POST /simplify in hybrid mode executes deterministically and provides valid response."""
        mock_llm.return_value = "The team started an inquiry before making clear plans."
        payload = {
            "text": "The committee initiated an inquiry prior to the formulation of comprehensive recommendations.",
            "mode": "hybrid",
        }
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("simplified_text", data)
        self.assertIn("rule_based_text", data)
        self.assertIn("evaluation_table", data)
        mock_llm.assert_called_once()

    def test_simplify_empty_input_rejected_with_422(self):
        """Empty string must be rejected with HTTP 422."""
        response = self.client.post("/simplify", json={"text": "", "mode": "rules"})
        self.assertEqual(response.status_code, 422)

    def test_simplify_whitespace_only_rejected_with_422(self):
        """Whitespace-only string must be rejected with HTTP 422."""
        response = self.client.post("/simplify", json={"text": "   \n\t  \r  ", "mode": "rules"})
        self.assertEqual(response.status_code, 422)

    def test_simplify_missing_text_rejected_with_422(self):
        """Missing 'text' field must be rejected with HTTP 422."""
        response = self.client.post("/simplify", json={"mode": "rules"})
        self.assertEqual(response.status_code, 422)

    def test_simplify_invalid_mode_rejected_with_422(self):
        """Invalid mode must be rejected with HTTP 422."""
        payload = {"text": "Valid text string for simplification.", "mode": "quantum_neural_engine"}
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_batch_simplify_preserves_dom_tokens(self):
        """POST /simplify/batch preserves DOM tokens ([[R1X]], [[R2X]]) without corruption."""
        text_with_tokens = (
            "The engineering department utilized [[R1X]] computational resources "
            "in order to facilitate [[R2X]] evaluation."
        )
        payload = {
            "texts": [text_with_tokens],
            "mode": "rules",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["total"], 1)
        self.assertEqual(data["processed"], 1)
        self.assertEqual(len(data["results"]), 1)

        simplified = data["results"][0]["simplified_text"]
        self.assertIn("[[R1X]]", simplified)
        self.assertIn("[[R2X]]", simplified)

    def test_batch_simplify_multiple_texts_and_stats(self):
        """POST /simplify/batch aggregates live statistics accurately."""
        texts = [
            "The organization utilized substantial resources in order to facilitate operations.",  # complex -> changed
            "Simple cat sat on mat.",  # simple -> unchanged
            "   ",  # whitespace -> skipped
        ]
        payload = {"texts": texts, "mode": "rules"}
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["total"], 3)
        self.assertEqual(data["skipped"], 1)
        self.assertEqual(data["processed"], 2)
        self.assertIn("changed", data)
        self.assertIn("unchanged", data)
        self.assertIn("kept", data)
        self.assertIn("fallback", data)
        self.assertEqual(data["changed"] + data["unchanged"], 2)

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_llm_failure_triggers_rules_fallback(self, mock_llm):
        """When LLM throws an exception in hybrid mode, batch simplifies via rules fallback."""
        mock_llm.side_effect = RuntimeError("Remote API connection refused")

        payload = {
            "texts": ["The committee utilized extensive resources in order to facilitate review."],
            "mode": "hybrid",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["total"], 1)
        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["selected_engine"], "rules")
        self.assertIn("fallback_reason", res)
        self.assertIn("used", res["simplified_text"].lower())

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_meaning_check_failure_triggers_fallback(self, mock_llm):
        """When LLM hallucinates numbers, meaning check fails and triggers rule fallback."""
        # Original has 500, candidate alters to 999
        mock_llm.return_value = "The team processed 999 items successfully."

        payload = {
            "texts": ["The team utilized 500 computational units in order to facilitate verification."],
            "mode": "hybrid",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["selected_engine"], "rules")
        self.assertIn("Meaning check failed", res["fallback_reason"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_dom_token_dropped_by_llm_triggers_fallback(self, mock_llm):
        """When LLM omits DOM tokens ([[R1X]]), safeguard detects it and falls back to rules."""
        # LLM omits [[R1X]] entirely
        mock_llm.return_value = "The team used modern tools to help the project."

        payload = {
            "texts": ["The team utilized [[R1X]] in order to facilitate the project."],
            "mode": "hybrid",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertIn("[[R1X]]", res["simplified_text"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_llm_mode_with_mocked_llm(self, mock_llm):
        """POST /simplify in llm mode returns full schema with rule baseline and evaluation table."""
        mock_llm.return_value = "The team used good computers to help the review."

        payload = {
            "text": "The committee utilized substantial computational resources in order to facilitate review.",
            "mode": "llm",
        }
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["simplified_text"], "The team used good computers to help the review.")
        self.assertIsNotNone(data["rule_based_text"])
        self.assertIsNotNone(data["rule_based_readability"])
        self.assertIsNotNone(data["rule_based_comparison"])
        self.assertIsNotNone(data["llm_text"])
        self.assertIsNotNone(data["llm_readability"])
        self.assertIsNotNone(data["rule_vs_llm"])
        self.assertIsInstance(data["evaluation_table"], list)

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_dom_token_fallback_rebuilds_evaluation_table(self, mock_llm):
        """When LLM omits DOM tokens in strict mode='llm', preserve original text without rule substitution and keep table in sync."""
        mock_llm.return_value = "The team used modern tools to help the project."

        payload = {
            "text": "The team utilized [[R1X]] in order to facilitate the project.",
            "mode": "llm",
        }
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["fallback_used"])
        self.assertEqual(data["selected_engine"], "llm")
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")
        self.assertEqual(data["simplified_text"], payload["text"])
        self.assertIn("[[R1X]]", data["simplified_text"])
        self.assertIsNotNone(data["rule_based_readability"])
        self.assertIsNotNone(data["rule_based_comparison"])

        # Confirm evaluation table 'final' column matches the actual simplified readability
        final_grade_row = next(r for r in data["evaluation_table"] if r["key"] == "flesch_kincaid_grade")
        self.assertAlmostEqual(final_grade_row["final"], data["simplified_readability"]["flesch_kincaid_grade"], places=2)
        self.assertIsNotNone(final_grade_row["rules"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_dom_token_hybrid_fallback_rebuilds_evaluation_table(self, mock_llm):
        """When LLM omits DOM tokens in mode='hybrid', fall back to rules and keep evaluation table in sync."""
        mock_llm.return_value = "The team used modern tools to help the project."

        payload = {
            "text": "The team utilized [[R1X]] in order to facilitate the project.",
            "mode": "hybrid",
        }
        response = self.client.post("/simplify", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["fallback_used"])
        self.assertIn("[[R1X]]", data["simplified_text"])
        self.assertEqual(data["selected_engine"], "rules")
        final_grade_row = next(r for r in data["evaluation_table"] if r["key"] == "flesch_kincaid_grade")
        self.assertAlmostEqual(final_grade_row["final"], data["simplified_readability"]["flesch_kincaid_grade"], places=2)

    def test_batch_simplify_empty_list(self):
        """POST /simplify/batch handles empty texts list cleanly."""
        response = self.client.post("/simplify/batch", json={"texts": [], "mode": "rules"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["processed"], 0)
        self.assertEqual(data["changed"], 0)
        self.assertEqual(data["results"], [])

    def test_batch_simplify_invalid_mode_rejected_with_422(self):
        """POST /simplify/batch rejects invalid mode with HTTP 422."""
        payload = {"texts": ["Some sample text."], "mode": "invalid_engine_mode"}
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_batch_simplify_missing_texts_rejected_with_422(self):
        """POST /simplify/batch rejects missing texts field with HTTP 422."""
        response = self.client.post("/simplify/batch", json={"mode": "rules"})
        self.assertEqual(response.status_code, 422)

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_meaning_check_failure_in_llm_mode_triggers_fallback(self, mock_llm):
        """When mode='llm' and LLM alters numbers, batch endpoint preserves original text without rule substitution."""
        mock_llm.return_value = "The team processed 999 items successfully."

        payload = {
            "texts": ["The team utilized 500 computational units in order to facilitate verification."],
            "mode": "llm",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["selected_engine"], "llm")
        self.assertFalse(res["changed"])
        self.assertEqual(res["status"], "unchanged")
        self.assertEqual(res["simplified_text"], payload["texts"][0])
        self.assertIn("Meaning check failed", res["fallback_reason"])
        self.assertIn("500", res["simplified_text"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_duplicate_and_extra_dom_tokens_detected(self, mock_llm):
        """When LLM hallucinates duplicate or extra DOM tokens, safeguard falls back to rules."""
        # Original had [[R1X]], candidate adds a duplicated [[R1X]] and [[R99X]]
        mock_llm.return_value = "The team used [[R1X]] and [[R1X]] and [[R99X]] to help review."

        payload = {
            "texts": ["The team utilized [[R1X]] in order to facilitate review."],
            "mode": "hybrid",
        }
        response = self.client.post("/simplify/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["selected_engine"], "rules")
        # Rule output must have exactly one [[R1X]] and no [[R99X]]
        self.assertEqual(res["simplified_text"].count("[[R1X]]"), 1)
        self.assertNotIn("[[R99X]]", res["simplified_text"])

    def test_cors_headers_present(self):
        """Verify CORS headers allow cross-origin requests from web extension."""
        headers = {"Origin": "chrome-extension://abcdefghijklmnop"}
        response = self.client.get("/health", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.headers.get("access-control-allow-origin"), ["*", "chrome-extension://abcdefghijklmnop"])

    def test_simplify_micro_edit_false_positive_filtered_out(self):
        """A single micro-edit in a long paragraph must not be flagged changed: True under default noticeable sensitivity."""
        micro_edit_paragraph = (
            "The university confirmed that students may purchase books on Monday morning for their classes "
            "across the academic department. The faculty members prepared their lecture halls and reviewed "
            "reading lists to ensure a smooth transition into the semester. Students arrived on campus from "
            "various regions, bringing their personal belongings and settling into their assigned dormitory "
            "rooms before the orientation events began."
        )
        response = self.client.post("/simplify", json={"text": micro_edit_paragraph, "mode": "rules", "sensitivity": "noticeable"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")
        self.assertEqual(data["sensitivity"], "noticeable")
        self.assertIn("buy", data["simplified_text"])

    def test_simplify_micro_edit_included_under_subtle_mode(self):
        """Under 'subtle' sensitivity, any micro-edit must be marked changed: True."""
        micro_edit_paragraph = (
            "The university confirmed that students may purchase books on Monday morning for their classes "
            "across the academic department. The faculty members prepared their lecture halls and reviewed "
            "reading lists to ensure a smooth transition into the semester. Students arrived on campus from "
            "various regions, bringing their personal belongings and settling into their assigned dormitory "
            "rooms before the orientation events began."
        )
        response = self.client.post("/simplify", json={"text": micro_edit_paragraph, "mode": "rules", "sensitivity": "subtle"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["changed"])
        self.assertEqual(data["status"], "changed")
        self.assertEqual(data["sensitivity"], "subtle")

    def test_simplify_aggressive_mode_requires_higher_threshold(self):
        """Aggressive mode suppresses micro-edits with grade reduction < 1.5 grades."""
        micro_edit_paragraph = (
            "The university confirmed that students may purchase books on Monday morning for their classes "
            "across the academic department. The faculty members prepared their lecture halls and reviewed "
            "reading lists to ensure a smooth transition into the semester. Students arrived on campus from "
            "various regions, bringing their personal belongings and settling into their assigned dormitory "
            "rooms before the orientation events began."
        )
        response = self.client.post("/simplify", json={"text": micro_edit_paragraph, "mode": "rules", "sensitivity": "aggressive"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")

    def test_sentence_split_triggers_changed_in_aggressive_mode(self):
        """A sentence split triggers changed: True even in aggressive mode."""
        complex_sentence = (
            "Although the software framework requires substantial computational resources, "
            "it provides intelligent assistance to users who experience cognitive difficulties."
        )
        response = self.client.post("/simplify", json={"text": complex_sentence, "mode": "rules", "sensitivity": "aggressive"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["changed"])
        self.assertEqual(data["status"], "changed")

    def test_batch_simplify_with_sensitivity_and_micro_edits(self):
        """Batch simplification correctly categorizes micro-edits and reports unchanged count."""
        micro_edit_paragraph = (
            "The university confirmed that students may purchase books on Monday morning for their classes "
            "across the academic department. The faculty members prepared their lecture halls and reviewed "
            "reading lists to ensure a smooth transition into the semester. Students arrived on campus from "
            "various regions, bringing their personal belongings and settling into their assigned dormitory "
            "rooms before the orientation events began."
        )
        complex_paragraph = (
            "The organization utilized substantial computational resources in order to facilitate "
            "data retrieval operations and accelerate system throughput."
        )

        # Test Noticeable (default)
        payload_noticeable = {
            "texts": [micro_edit_paragraph, complex_paragraph],
            "mode": "rules",
            "sensitivity": "noticeable",
        }
        res_notic = self.client.post("/simplify/batch", json=payload_noticeable)
        self.assertEqual(res_notic.status_code, 200)
        data_notic = res_notic.json()
        self.assertEqual(data_notic["total"], 2)
        self.assertEqual(data_notic["processed"], 2)
        self.assertEqual(data_notic["changed"], 1)
        self.assertEqual(data_notic["unchanged"], 1)
        self.assertFalse(data_notic["results"][0]["changed"])
        self.assertEqual(data_notic["results"][0]["status"], "unchanged")
        self.assertTrue(data_notic["results"][1]["changed"])
        self.assertEqual(data_notic["results"][1]["status"], "changed")

        # Test Subtle
        payload_subtle = {
            "texts": [micro_edit_paragraph, complex_paragraph],
            "mode": "rules",
            "sensitivity": "subtle",
        }
        res_subtle = self.client.post("/simplify/batch", json=payload_subtle)
        self.assertEqual(res_subtle.status_code, 200)
        data_subtle = res_subtle.json()
        self.assertEqual(data_subtle["changed"], 2)
        self.assertEqual(data_subtle["unchanged"], 0)
        self.assertTrue(data_subtle["results"][0]["changed"])
        self.assertTrue(data_subtle["results"][1]["changed"])

    def test_invalid_sensitivity_rejected_with_422(self):
        """Invalid sensitivity values are rejected with HTTP 422."""
        res_single = self.client.post("/simplify", json={"text": "Simple test string.", "sensitivity": "hyper_ultra"})
        self.assertEqual(res_single.status_code, 422)

        res_batch = self.client.post("/simplify/batch", json={"texts": ["Simple test string."], "sensitivity": "hyper_ultra"})
        self.assertEqual(res_batch.status_code, 422)

    def test_word_mod_ratio_with_curly_apostrophes(self):
        """Word modification ratio handles unicode typographic apostrophes properly."""
        from api import calculate_word_mod_ratio
        orig = "The user’s guide clearly says don’t perform unauthorized modifications."
        simp = "The user’s guide clearly says do not perform unauthorized modifications."
        ratio = calculate_word_mod_ratio(orig, simp)
        # Only 'don’t' changed to 'do not' out of 8 words: ratio should be around 1-2 words mod (~12-25%)
        self.assertGreater(ratio, 0.08)
        self.assertLess(ratio, 0.40)

    def test_word_mod_ratio_with_transposed_phrases(self):
        """SequenceMatcher word alignment prevents false 100% diff when clauses shift with same length."""
        from api import calculate_word_mod_ratio
        orig = "The fast red car drove past the green tree"
        simp = "Past the green tree the fast red car drove"
        ratio = calculate_word_mod_ratio(orig, simp)
        # Position-by-position zip yields 100% diff (9/9). SequenceMatcher captures
        # the longest contiguous preserved block (5 words), reducing diff to 44.4%.
        self.assertLess(ratio, 0.50)

    def test_is_simplification_significant_none_resilience(self):
        """Threshold check safely handles None values inside readability dictionaries."""
        from api import is_simplification_significant
        orig = "The committee initiated an inquiry prior to the formulation of recommendations."
        simp = "The committee started an inquiry before making recommendations."
        # Should not raise TypeError even if readability metrics dict contains None values
        orig_read = {"flesch_kincaid_grade": None, "flesch_reading_ease": None, "sentence_count": None}
        simp_read = {"flesch_kincaid_grade": None, "flesch_reading_ease": None, "sentence_count": None}
        # word mod ratio will trigger significance under 'noticeable'
        sig = is_simplification_significant(orig, simp, orig_read, simp_read, sensitivity="noticeable")
        self.assertTrue(sig)

    def test_simplify_single_returns_original_text(self):
        """POST /simplify response includes original_text field."""
        text = "The organization utilized computational resources."
        res = self.client.post("/simplify", json={"text": text, "mode": "rules"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("original_text", data)
        self.assertEqual(data["original_text"], text)

    @patch("hybrid_engine.simplify_with_llm")
    def test_default_mode_is_llm_and_default_model_is_none(self, mock_llm):
        """Omitting mode and model defaults to mode='llm' and model=None (never 'default')."""
        mock_llm.return_value = "The team used big computers to help the test."
        res = self.client.post(
            "/simplify",
            json={"text": "The organization utilized substantial computational resources in order to facilitate evaluation."},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["mode"], "llm")
        self.assertEqual(data["selected_engine"], "llm")
        self.assertIsNone(mock_llm.call_args.kwargs["model"])

        mock_llm.reset_mock()
        res_batch = self.client.post(
            "/simplify/batch",
            json={"texts": ["The organization utilized substantial computational resources in order to facilitate evaluation."]},
        )
        self.assertEqual(res_batch.status_code, 200)
        batch_data = res_batch.json()
        self.assertEqual(batch_data["mode"], "llm")
        self.assertIsNone(mock_llm.call_args.kwargs["model"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_model_default_string_and_whitespace_normalized_to_none(self, mock_llm):
        """Passing model='default', whitespace, or empty string normalizes to None; explicit 0.0 temperature is preserved."""
        mock_llm.return_value = "The team used big computers."
        for bad_model in ("default", " DEFAULT ", "", "   ", None):
            mock_llm.reset_mock()
            res = self.client.post(
                "/simplify",
                json={
                    "text": "The organization utilized substantial computational resources.",
                    "model": bad_model,
                    "temperature": 0.0,
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertIsNone(mock_llm.call_args.kwargs["model"])
            self.assertEqual(mock_llm.call_args.kwargs["temperature"], 0.0)

        mock_llm.reset_mock()
        res_explicit = self.client.post(
            "/simplify/batch",
            json={
                "texts": ["The organization utilized substantial computational resources."],
                "model": "  llama-3.3-70b-versatile  ",
            },
        )
        self.assertEqual(res_explicit.status_code, 200)
        self.assertEqual(mock_llm.call_args.kwargs["model"], "llama-3.3-70b-versatile")

    @patch("hybrid_engine.simplify_with_llm")
    def test_ai_mode_alias_normalized_to_llm(self, mock_llm):
        """Mode 'ai' (case-insensitive) normalizes to 'llm' on /simplify and /simplify/batch."""
        mock_llm.return_value = "The team used big computers."
        res_single = self.client.post(
            "/simplify",
            json={"text": "The organization utilized computational resources.", "mode": " AI "},
        )
        self.assertEqual(res_single.status_code, 200)
        self.assertEqual(res_single.json()["mode"], "llm")

        res_batch = self.client.post(
            "/simplify/batch",
            json={"texts": ["The organization utilized computational resources."], "mode": "ai"},
        )
        self.assertEqual(res_batch.status_code, 200)
        self.assertEqual(res_batch.json()["mode"], "llm")

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_llm_mode_surfaces_api_errors_without_rule_fallback(self, mock_llm):
        """Strict mode='llm' surfaces LLM errors as non-200 HTTPException rather than silently using rules."""
        from llm_simplifier import LLMAPIError, GeminiNotAvailableError

        cases = [
            (LLMAPIError("HTTP 429 rate limit exceeded", status_code=429, detail="Rate limit exceeded"), 429),
            (LLMAPIError("HTTP 404 model_not_found", status_code=404, detail="The model does not exist"), 502),
            (LLMAPIError("HTTP 401 unauthorized", status_code=401, detail="Invalid API key"), 401),
            (GeminiNotAvailableError("google-genai missing"), 503),
            (RuntimeError("Connection reset by peer"), 502),
        ]
        for exc, expected_status in cases:
            mock_llm.side_effect = exc
            res = self.client.post(
                "/simplify",
                json={"text": "The organization utilized substantial computational resources.", "mode": "llm"},
            )
            self.assertEqual(res.status_code, expected_status)
            self.assertTrue(len(res.json().get("detail", "")) > 0)

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_llm_mode_surfaces_api_errors_without_rule_fallback(self, mock_llm):
        """Batch /simplify/batch in mode='llm' raises HTTP error on LLM failure instead of returning 200 with rules."""
        from llm_simplifier import LLMAPIError

        cases = [
            (LLMAPIError("HTTP 429 rate_limit_exceeded", status_code=429, detail="Too many requests"), 429),
            (LLMAPIError("HTTP 404 model_not_found", status_code=404, detail="Model not found"), 502),
            (LLMAPIError("HTTP 401 invalid_api_key", status_code=401, detail="Invalid API key"), 401),
            (RuntimeError("Upstream timeout"), 502),
        ]
        for exc, expected_status in cases:
            mock_llm.side_effect = exc
            res = self.client.post(
                "/simplify/batch",
                json={"texts": ["The organization utilized substantial computational resources."], "mode": "llm"},
            )
            self.assertEqual(res.status_code, expected_status)
            self.assertTrue(len(res.json().get("detail", "")) > 0)

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_meaning_check_failure_in_llm_mode_preserves_original(self, mock_llm):
        """In single /simplify mode='llm', meaning check failure preserves original text without rule substitution."""
        mock_llm.return_value = "The team processed 999 items."
        orig = "The team utilized 500 computational units in order to facilitate verification."
        res = self.client.post("/simplify", json={"text": orig, "mode": "llm"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["fallback_used"])
        self.assertEqual(data["selected_engine"], "llm")
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")
        self.assertEqual(data["simplified_text"], orig)
        self.assertIn("Meaning check failed", data["fallback_reason"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_dom_token_dropped_in_llm_mode_preserves_original(self, mock_llm):
        """In /simplify/batch mode='llm', missing DOM token preserves original text without rule substitution."""
        mock_llm.return_value = "The team used modern tools to help the project."
        orig = "The team utilized [[R1X]] in order to facilitate the project."
        res = self.client.post("/simplify/batch", json={"texts": [orig], "mode": "llm"})
        self.assertEqual(res.status_code, 200)
        item = res.json()["results"][0]
        self.assertTrue(item["fallback_used"])
        self.assertEqual(item["selected_engine"], "llm")
        self.assertFalse(item["changed"])
        self.assertEqual(item["status"], "unchanged")
        self.assertEqual(item["simplified_text"], orig)
        self.assertIn("[[R1X]]", item["simplified_text"])

    def test_aggressive_mode_blocks_false_positives_from_splits_and_low_word_mod(self):
        """Aggressive mode requires both grade_reduction >= 1.5 and word_mod_ratio >= 0.08."""
        from api import is_simplification_significant

        # Sentence split with tiny grade reduction (< 1.5) must be False in aggressive mode
        orig = "The team read the report and they wrote a summary for the group today."
        simp = "The team read the report. They wrote a summary for the group today."
        orig_read = {"flesch_kincaid_grade": 7.0, "flesch_reading_ease": 70.0, "sentence_count": 1}
        simp_read = {"flesch_kincaid_grade": 6.2, "flesch_reading_ease": 73.0, "sentence_count": 2}
        self.assertFalse(is_simplification_significant(orig, simp, orig_read, simp_read, sensitivity="aggressive"))

        # High grade reduction with tiny word_mod_ratio (< 0.08) must be False in aggressive mode
        long_orig = " ".join(["word"] * 30) + " utilize."
        long_simp = " ".join(["word"] * 30) + " use."
        self.assertFalse(
            is_simplification_significant(
                long_orig,
                long_simp,
                {"flesch_kincaid_grade": 10.0, "flesch_reading_ease": 50.0, "sentence_count": 1},
                {"flesch_kincaid_grade": 8.0, "flesch_reading_ease": 65.0, "sentence_count": 1},
                sensitivity="aggressive",
            )
        )

        # Whitespace-only difference (e.g., from HTML whitespace collapse) must be False even in subtle mode
        self.assertFalse(
            is_simplification_significant(
                "Read   [[R1X]]   for more details.",
                "Read [[R1X]] for more details.",
                orig_read,
                orig_read,
                sensitivity="subtle",
            )
        )

    @patch("hybrid_engine.simplify_with_llm")
    def test_aggressive_mode_dom_tokens_do_not_trigger_spacy_split_false_positive(self, mock_llm):
        """DOM tokens like [[R1X]] must not trigger spurious spaCy sentence splits or aggressive false positives."""
        orig = "Visit [[R1X]] today to read [[R2X]] on our site."
        # Minor synonym swap on already-simple DOM-token sentence (grade reduction < 1.5)
        mock_llm.return_value = "See [[R1X]] today to view [[R2X]] on our site."
        res = self.client.post(
            "/simplify",
            json={"text": orig, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")

        res_batch = self.client.post(
            "/simplify/batch",
            json={"texts": [orig], "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(res_batch.status_code, 200)
        self.assertFalse(res_batch.json()["results"][0]["changed"])
        self.assertEqual(res_batch.json()["results"][0]["status"], "unchanged")

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_ultra_easy_skips_meaning_rejection_and_returns_reduction_pct(self, mock_llm):
        """level='ultra_easy' bypasses meaning rejection and returns word_reduction_pct."""
        orig = (
            "In 1998, Stanford researchers Dr. Jane Smith and Dr. Alan Lee utilized substantial "
            "computational infrastructure to evaluate 450 distributed clinical datasets."
        )
        mock_llm.return_value = "Scientists used big computers to test data."
        res = self.client.post(
            "/simplify",
            json={"text": orig, "mode": "llm", "level": "ultra_easy", "speed": "fast"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["changed"])
        self.assertFalse(data["fallback_used"])
        self.assertEqual(data["level"], "ultra_easy")
        self.assertEqual(data["speed"], "fast")
        self.assertGreater(data["word_reduction_pct"], 40.0)
        self.assertEqual(data["simplified_text"], "Scientists used big computers to test data.")

    def test_simplify_invalid_level_and_speed_rejected_with_422(self):
        """Invalid level or speed values return HTTP 422."""
        r1 = self.client.post("/simplify", json={"text": "Valid sentence here.", "level": "extreme"})
        self.assertEqual(r1.status_code, 422)
        r2 = self.client.post("/simplify", json={"text": "Valid sentence here.", "speed": "ludicrous"})
        self.assertEqual(r2.status_code, 422)
        r3 = self.client.post("/simplify/batch", json={"texts": ["Valid sentence."], "level": "extreme"})
        self.assertEqual(r3.status_code, 422)

    @patch("api.simplify_packed_batch_with_llm")
    def test_batch_simplify_packed_mode_multi_group_order_and_impact_stats(self, mock_packed):
        """POST /simplify/batch with packed=True processes multi-group batches, preserves order, and computes impact stats."""
        def fake_packed(texts, **kwargs):
            return [f"Simple short text {i}." for i, _ in enumerate(texts)]

        mock_packed.side_effect = fake_packed
        inputs = [
            f"Paragraph {i}: Although the administration utilized substantial computational infrastructure to facilitate evaluations, outcomes remained mixed."
            for i in range(7)
        ]
        inputs.insert(2, "   ")  # skipped item in the middle

        res = self.client.post(
            "/simplify/batch",
            json={"texts": inputs, "mode": "llm", "level": "ultra_easy", "speed": "fast", "packed": True},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 8)
        self.assertEqual(data["skipped"], 1)
        self.assertEqual(data["processed"], 7)
        self.assertEqual(data["changed"], 7)
        self.assertTrue(data["packed"])
        self.assertEqual([r["index"] for r in data["results"]], list(range(8)))
        self.assertEqual(data["results"][2]["status"], "skipped")
        self.assertGreater(data["word_reduction_pct"], 50.0)
        self.assertIsNotNone(data["avg_grade_before"])
        self.assertIsNotNone(data["avg_grade_after"])
        self.assertEqual(mock_packed.call_count, 2)  # 5 + 2 items across 2 groups

    @patch("api.simplify_packed_batch_with_llm")
    def test_batch_simplify_packed_mode_error_handling_llm_vs_hybrid(self, mock_packed):
        """Packed batch raises HTTP 429 in strict llm mode and falls back to rules in hybrid mode."""
        from llm_simplifier import LLMAPIError
        mock_packed.side_effect = LLMAPIError("Rate limit", status_code=429, detail="Too many requests")
        texts = ["The organization utilized substantial computational resources in order to facilitate evaluation."] * 2

        r_llm = self.client.post(
            "/simplify/batch",
            json={"texts": texts, "mode": "llm", "packed": True},
        )
        self.assertEqual(r_llm.status_code, 429)

        r_hyb = self.client.post(
            "/simplify/batch",
            json={"texts": texts, "mode": "hybrid", "packed": True},
        )
        self.assertEqual(r_hyb.status_code, 200)
        hyb_data = r_hyb.json()
        self.assertEqual(hyb_data["fallback"], 2)
        self.assertEqual(hyb_data["results"][0]["selected_engine"], "rules")

    @patch("hybrid_engine.simplify_with_llm")
    def test_batch_simplify_fast_non_packed_parallel_preserves_order(self, mock_llm):
        """Non-packed speed='fast' executes concurrently while preserving exact output index order."""
        mock_llm.side_effect = lambda text, **kwargs: f"Easy: {text.split(':')[0]}"
        texts = [
            f"Item{i}: The engineering committee utilized substantial computational resources for evaluation."
            for i in range(4)
        ]
        res = self.client.post(
            "/simplify/batch",
            json={"texts": texts, "mode": "llm", "speed": "fast", "packed": False},
        )
        self.assertEqual(res.status_code, 200)
        results = res.json()["results"]
        self.assertEqual([r["index"] for r in results], [0, 1, 2, 3])
        for i, r in enumerate(results):
            self.assertEqual(r["simplified_text"], f"Easy: Item{i}")

    def test_map_llm_exception_to_http_uses_explicit_status_code_over_substring_heuristics(self):
        """Explicit upstream status_code takes precedence over misleading numbers/keywords in detail text."""
        from api import _map_llm_exception_to_http
        from llm_simplifier import LLMAPIError

        explicit_cases = [
            (LLMAPIError("HTTP 500 from https://api.groq.com: req_4019 failed", status_code=500), 502),
            (LLMAPIError("HTTP 404 from https://api.groq.com: model_4290 does not exist", status_code=404), 502),
            (LLMAPIError("HTTP 400 from https://api.groq.com: invalid field 4031", status_code=400), 400),
            (LLMAPIError("HTTP 502 Bad Gateway: upstream unauthorized proxy", status_code=502), 502),
            (LLMAPIError("HTTP 500 Internal Server Error: rate limit db unavailable", status_code=500), 502),
            (LLMAPIError("HTTP 403 Forbidden: error 401", status_code=403), 403),
            (LLMAPIError("HTTP 429 Too Many Requests: forbidden 403", status_code=429), 429),
            (LLMAPIError("HTTP 503 Unavailable: 401", status_code=503), 503),
            (LLMAPIError("HTTP 401 Unauthorized: rate limit", status_code=401), 401),
        ]
        for exc, expected_code in explicit_cases:
            mapped = _map_llm_exception_to_http(exc)
            self.assertEqual(mapped.status_code, expected_code, f"Failed for {exc}")

        heuristic_cases = [
            (LLMAPIError("429 rate limit reached", status_code=None), 429),
            (LLMAPIError("Unauthorized access", status_code=None), 401),
            (LLMAPIError("Forbidden resource", status_code=None), 403),
            (LLMAPIError("Service unavailable", status_code=None), 503),
            (RuntimeError("Connection reset by peer"), 502),
        ]
        for exc, expected_code in heuristic_cases:
            mapped = _map_llm_exception_to_http(exc)
            self.assertEqual(mapped.status_code, expected_code, f"Failed heuristic for {exc}")

    @patch("urllib.request.urlopen")
    def test_empty_or_null_llm_content_surfaces_502_in_llm_mode(self, mock_urlopen):
        """Null or blank LLM completion content surfaces HTTP 502 in mode='llm' instead of 200 fallback."""
        import json

        for bad_payload in (
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": "   "}}]},
            {"choices": []},
        ):
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(bad_payload).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            mock_urlopen.return_value = mock_resp

            res_single = self.client.post(
                "/simplify",
                json={
                    "text": "The organization utilized substantial computational resources.",
                    "mode": "llm",
                    "provider": "openai",
                    "api_key": "sk_test",
                },
            )
            self.assertEqual(res_single.status_code, 502, res_single.text)
            self.assertTrue(len(res_single.json().get("detail", "")) > 0)

            res_batch = self.client.post(
                "/simplify/batch",
                json={
                    "texts": ["The organization utilized substantial computational resources."],
                    "mode": "llm",
                    "provider": "openai",
                    "api_key": "sk_test",
                },
            )
            self.assertEqual(res_batch.status_code, 502, res_batch.text)
            self.assertTrue(len(res_batch.json().get("detail", "")) > 0)

    @patch("hybrid_engine.simplify_with_llm")
    def test_normalize_for_readability_separates_punctuation_and_blocks_aggressive_false_positive(self, mock_llm):
        """_normalize_for_readability separates preceding punctuation from substituted 'item' without gluing."""
        from api import _normalize_for_readability, _readability_for_significance, is_simplification_significant

        orig = "Visit conditions.[[R3X]] here and read [[R1X]] now."
        simp = "See conditions.[[R3X]] here and read [[R1X]] now."

        self.assertEqual(_normalize_for_readability(orig), "Visit conditions. item here and read item now.")
        self.assertEqual(_normalize_for_readability("Read[[R1X]]today."), "Read item today.")

        orig_read = _readability_for_significance(orig)
        simp_read = _readability_for_significance(simp)
        self.assertEqual(orig_read["word_count"], 8)
        self.assertEqual(orig_read["sentence_count"], 2)
        self.assertFalse(is_simplification_significant(orig, simp, orig_read, simp_read, sensitivity="aggressive"))

        mock_llm.return_value = simp
        res = self.client.post(
            "/simplify",
            json={"text": orig, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["changed"])
        self.assertEqual(res.json()["status"], "unchanged")

    def test_word_mod_ratio_distinguishes_dom_tokens_from_literal_token_name(self):
        """calculate_word_mod_ratio matches [[R1X]] case-insensitively as atomic token distinct from 'r1x'."""
        from api import calculate_word_mod_ratio

        self.assertEqual(calculate_word_mod_ratio("Use [[R1X]] today.", "Use [[R1X]] today."), 0.0)
        ratio = calculate_word_mod_ratio("Use [[R1X]] today.", "Use r1x today.")
        self.assertGreater(ratio, 0.3)
        self.assertAlmostEqual(
            calculate_word_mod_ratio("Use [[R1X]] and [[R2X]] today.", "Use [[R1X]] and [[R2X]] now."),
            1.0 / 5.0,
            places=4,
        )

    @patch("hybrid_engine.simplify_with_llm")
    def test_single_simplify_endpoint_does_not_serve_stale_cache_on_subsequent_error(self, mock_llm):
        """POST /simplify passes use_cache=False so upstream errors surface cleanly even after an earlier success."""
        from llm_simplifier import LLMAPIError, clear_simplification_cache

        clear_simplification_cache()
        orig = "The organization utilized substantial computational resources in order to facilitate evaluation."
        mock_llm.return_value = "The group used big computers to run tests."

        r1 = self.client.post(
            "/simplify",
            json={"text": orig, "mode": "llm", "level": "ultra_easy", "speed": "fast"},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(mock_llm.call_args.kwargs.get("use_cache"), False)

        mock_llm.side_effect = LLMAPIError("Rate limit", status_code=429, detail="Upstream 429")
        r2 = self.client.post(
            "/simplify",
            json={"text": orig, "mode": "llm", "level": "ultra_easy", "speed": "fast"},
        )
        self.assertEqual(r2.status_code, 429)


if __name__ == "__main__":
    unittest.main()
