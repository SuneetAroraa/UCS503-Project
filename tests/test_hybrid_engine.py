import unittest
from unittest.mock import MagicMock, patch

from hybrid_engine import (
    simplify_hybrid,
    format_evaluation_table,
    build_evaluation_table,
)
from llm_simplifier import simplify_with_gemini, simplify_many_with_gemini, GeminiAPIError


class TestHybridEngine(unittest.TestCase):
    def setUp(self):
        self.sample_text = (
            "Although the administration utilized substantial computational resources in order to facilitate "
            "the evaluation, the methodology demonstrated significant improvements; subsequently, the team "
            "conducted an investigation, which will assist future initiatives."
        )

    def test_rules_mode_uses_offline_rules(self):
        res = simplify_hybrid(self.sample_text, mode="rules")
        self.assertEqual(res["mode"], "rules")
        self.assertEqual(res["selected_engine"], "rules")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])
        self.assertIsNone(res["llm_simplified_text"])
        self.assertTrue(len(res["simplified_text"]) > 0)
        self.assertEqual(res["simplified_text"], res["rule_simplified_text"])

    def test_hybrid_mode_success_with_llm(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = (
            "The team used big computers to help the test. "
            "The method showed great gains. "
            "Then, the team ran a study. "
            "This study will help future work."
        )
        mock_client.models.generate_content.return_value = mock_response

        res = simplify_hybrid(self.sample_text, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "llm")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])
        self.assertEqual(res["simplified_text"], mock_response.text)
        self.assertIsNotNone(res["meaning_check"])
        self.assertTrue(res["meaning_check"]["passed"])

    def test_hybrid_mode_fallback_on_api_error(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("API quota exceeded")

        res = simplify_hybrid(self.sample_text, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "rules")
        self.assertTrue(res["fallback_used"])
        self.assertIn("API quota exceeded", res["fallback_reason"])
        self.assertEqual(res["simplified_text"], res["rule_simplified_text"])

    def test_hybrid_mode_fallback_on_meaning_check_failure(self):
        text_with_facts = (
            "In 2024, Google did not observe adverse effects in 85% of the 450 participants."
        )
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Mock LLM alters percentage from 85% to 50% and drops Google
        mock_response.text = (
            "In 2024, the team did not see bad side effects in 50% of the 450 participants."
        )
        mock_client.models.generate_content.return_value = mock_response

        res = simplify_hybrid(text_with_facts, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "rules")
        self.assertTrue(res["fallback_used"])
        self.assertIn("Meaning check failed", res["fallback_reason"])
        self.assertEqual(res["simplified_text"], res["rule_simplified_text"])

    def test_llm_mode_direct_invocation(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Plain English simplified sentence."
        mock_client.models.generate_content.return_value = mock_response

        res = simplify_hybrid("A complex input sentence.", mode="llm", client=mock_client)
        self.assertEqual(res["mode"], "llm")
        self.assertEqual(res["selected_engine"], "llm")
        self.assertEqual(res["simplified_text"], "Plain English simplified sentence.")

    def test_invalid_mode_raises_error(self):
        with self.assertRaises(ValueError):
            simplify_hybrid(self.sample_text, mode="unsupported_mode")

    def test_empty_input_handled_gracefully(self):
        res = simplify_hybrid("", mode="rules")
        self.assertEqual(res["simplified_text"], "")
        self.assertEqual(res["selected_engine"], "rules")

    def test_evaluation_table_structure_and_formatting(self):
        res = simplify_hybrid(self.sample_text, mode="rules")
        table = res["evaluation_table"]
        self.assertTrue(len(table) >= 7)

        keys = [row["key"] for row in table]
        self.assertIn("flesch_reading_ease", keys)
        self.assertIn("flesch_kincaid_grade", keys)
        self.assertIn("average_sentence_length", keys)
        self.assertIn("difficult_word_count", keys)
        self.assertIn("smog_index", keys)

        formatted = format_evaluation_table(res)
        self.assertIn("READABILITY METRICS COMPARISON REPORT", formatted)
        self.assertIn("Flesch Reading Ease", formatted)
        self.assertIn("Engine Selected", formatted)

    def test_llm_simplifier_model_fallback(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Fallback model output."

        def side_effect(model, contents, config):
            if model == "gemini-2.5-flash":
                raise RuntimeError("gemini-2.5-flash not available")
            elif model == "gemini-1.5-flash":
                return mock_response
            raise RuntimeError(f"Unexpected model {model}")

        mock_client.models.generate_content.side_effect = side_effect

        output = simplify_with_gemini("Sample text", client=mock_client)
        self.assertEqual(output, "Fallback model output.")

    def test_simplify_many_with_gemini(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Simplified."
        mock_client.models.generate_content.return_value = mock_response

        outputs = simplify_many_with_gemini(
            ["Sentence one.", "Sentence two."], client=mock_client
        )
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0], "Simplified.")

    def test_simplify_many_empty_texts_without_client(self):
        outputs = simplify_many_with_gemini(["", "   "])
        self.assertEqual(outputs, ["", "   "])

    def test_clean_response_text_quotes(self):
        from llm_simplifier import _clean_response_text
        self.assertEqual(_clean_response_text('"A simplified text."'), "A simplified text.")
        self.assertEqual(_clean_response_text("'Another simplified text.'"), "Another simplified text.")
        self.assertEqual(_clean_response_text('```\nInside fences\n```'), "Inside fences")

    def test_main_process_text_wrapper(self):
        try:
            from code.python.main import process_text
        except ImportError:
            from main import process_text
        res = process_text(self.sample_text, mode="rules")
        self.assertEqual(res["mode"], "rules")
        self.assertIn("simplified_text", res)
        self.assertIn("formatted_table", res)

    @patch("urllib.request.urlopen")
    def test_call_openai_compatible_mocked(self, mock_urlopen):
        import io
        import json
        from llm_simplifier import call_openai_compatible

        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({
            "choices": [{"message": {"content": "Short simple sentence."}}]
        }).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        res = call_openai_compatible(
            text="Complex text input.",
            api_key="test_key",
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.3-70b-versatile",
        )
        self.assertEqual(res, "Short simple sentence.")

    @patch("llm_simplifier.call_openai_compatible")
    def test_simplify_with_llm_groq_routing(self, mock_call):
        from llm_simplifier import simplify_with_llm
        mock_call.return_value = "Groq simplified output."

        out = simplify_with_llm(
            "Some text to simplify",
            provider="groq",
            api_key="test_gsk_key",
        )
        self.assertEqual(out, "Groq simplified output.")
        mock_call.assert_called_once()

    def test_hybrid_mode_fallback_on_currency_mismatch(self):
        orig = "In 2024, the department invested $50 million in new systems."
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "In 2024, the department invested 50% in new systems."
        mock_client.models.generate_content.return_value = mock_resp

        res = simplify_hybrid(orig, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "rules")
        self.assertTrue(res["fallback_used"])
        self.assertIn("Meaning check failed", res["fallback_reason"])
        self.assertEqual(res["simplified_text"], res["rule_simplified_text"])

    def test_hybrid_mode_fallback_on_sentiment_flip(self):
        orig = "The clinical trial was a disastrous failure for the hospital."
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "The clinical trial was a great success for the hospital."
        mock_client.models.generate_content.return_value = mock_resp

        res = simplify_hybrid(orig, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "rules")
        self.assertTrue(res["fallback_used"])
        self.assertIn("Meaning check failed", res["fallback_reason"])
        self.assertEqual(res["simplified_text"], res["rule_simplified_text"])

    def test_hybrid_mode_success_with_scale_and_currency(self):
        orig = "In July 1995, Microsoft invested $50 million in new facilities."
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "In 1995, Microsoft invested $50M in new facilities."
        mock_client.models.generate_content.return_value = mock_resp

        res = simplify_hybrid(orig, mode="hybrid", client=mock_client)
        self.assertEqual(res["selected_engine"], "llm")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["fallback_reason"])
        self.assertEqual(res["simplified_text"], mock_resp.text)
        self.assertTrue(res["meaning_check"]["passed"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_hybrid_defaults_to_llm_mode_and_none_model(self, mock_llm):
        mock_llm.return_value = "The team used big computers."
        res = simplify_hybrid(self.sample_text)
        self.assertEqual(res["mode"], "llm")
        self.assertEqual(res["selected_engine"], "llm")
        self.assertIsNone(mock_llm.call_args.kwargs["model"])

        mock_llm.reset_mock()
        res_ai = simplify_hybrid(self.sample_text, mode=" AI ", model=" DEFAULT ")
        self.assertEqual(res_ai["mode"], "llm")
        self.assertIsNone(mock_llm.call_args.kwargs["model"])

    @patch("hybrid_engine.simplify_with_llm")
    def test_simplify_hybrid_llm_mode_propagates_errors_without_rule_fallback(self, mock_llm):
        from llm_simplifier import LLMAPIError
        mock_llm.side_effect = LLMAPIError("HTTP 429 rate limit", status_code=429, detail="Rate limit")
        with self.assertRaises(LLMAPIError):
            simplify_hybrid(self.sample_text, mode="llm")

    def test_groq_default_models_order_and_system_instruction(self):
        from llm_simplifier import GROQ_DEFAULT_MODELS, SYSTEM_INSTRUCTION
        self.assertEqual(GROQ_DEFAULT_MODELS[0], "llama-3.3-70b-versatile")
        self.assertEqual(GROQ_DEFAULT_MODELS[1], "llama-3.1-8b-instant")
        self.assertIn("[[R<digits>X]]", SYSTEM_INSTRUCTION)
        self.assertIn("return it unchanged", SYSTEM_INSTRUCTION)
        self.assertNotIn("The trial went well.", SYSTEM_INSTRUCTION)

    @patch("llm_simplifier.simplify_with_gemini")
    @patch("llm_simplifier.call_anthropic")
    @patch("llm_simplifier.call_openai_compatible")
    def test_simplify_with_llm_never_passes_default_across_providers(
        self, mock_openai, mock_anthropic, mock_gemini
    ):
        import os
        from llm_simplifier import simplify_with_llm, DEFAULT_MODEL, GROQ_DEFAULT_MODELS

        mock_openai.return_value = "Ok."
        mock_anthropic.return_value = "Ok."
        mock_gemini.return_value = "Ok."

        bad_models = [None, "", "   ", "default", " DEFAULT "]
        with patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "gsk_test",
                "OPENAI_API_KEY": "sk_test",
                "ANTHROPIC_API_KEY": "ak_test",
                "GROQ_MODEL": "default",
                "OPENAI_MODEL": "  ",
                "ANTHROPIC_MODEL": "DEFAULT",
            },
            clear=False,
        ):
            for bad in bad_models:
                mock_openai.reset_mock()
                simplify_with_llm("Complex input.", provider="groq", model=bad)
                self.assertEqual(mock_openai.call_args.kwargs["model"], GROQ_DEFAULT_MODELS[0])

                mock_openai.reset_mock()
                simplify_with_llm("Complex input.", provider="openai", model=bad)
                self.assertEqual(mock_openai.call_args.kwargs["model"], "gpt-4o-mini")

                mock_anthropic.reset_mock()
                simplify_with_llm("Complex input.", provider="anthropic", model=bad)
                self.assertEqual(mock_anthropic.call_args.kwargs["model"], "claude-3-5-haiku-latest")

                mock_gemini.reset_mock()
                simplify_with_llm("Complex input.", provider="gemini", model=bad)
                self.assertEqual(mock_gemini.call_args.kwargs["model"], DEFAULT_MODEL)

    @patch("llm_simplifier.time.sleep")
    @patch("urllib.request.urlopen")
    def test_call_openai_compatible_retries_429_502_503_and_caps_retry_after(self, mock_urlopen, mock_sleep):
        import io
        import json
        import urllib.error
        from http.client import HTTPMessage
        from llm_simplifier import call_openai_compatible, LLMAPIError

        hdrs_large = HTTPMessage()
        hdrs_large["Retry-After"] = "60"
        err_429 = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            429,
            "Too Many Requests",
            hdrs_large,
            io.BytesIO(b'{"error": {"message": "Rate limit reached"}}'),
        )
        err_503 = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            503,
            "Service Unavailable",
            {"retry-after": "2"},
            io.BytesIO(b'{"error": {"message": "Temporarily unavailable"}}'),
        )
        ok_resp = MagicMock()
        ok_resp.read.return_value = json.dumps({
            "choices": [{"message": {"content": "Simple sentence."}}]
        }).encode("utf-8")
        ok_resp.__enter__.return_value = ok_resp

        mock_urlopen.side_effect = [err_429, err_503, ok_resp]
        res = call_openai_compatible(
            "Complex text.",
            api_key="gsk_test",
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.3-70b-versatile",
            max_retries=2,
            base_delay=1.0,
            max_delay=5.0,
        )
        self.assertEqual(res, "Simple sentence.")
        self.assertEqual(mock_urlopen.call_count, 3)
        # First retry capped from 60 -> 5.0; second retry uses dict retry-after=2.0
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [5.0, 2.0])

        # Exhausting retries raises LLMAPIError with status_code & detail (handles headers=None, fp=None safely)
        mock_sleep.reset_mock()
        mock_urlopen.reset_mock()
        mock_urlopen.side_effect = [
            urllib.error.HTTPError("https://api.groq.com/openai/v1/chat/completions", 502, "Bad Gateway", None, None),
            urllib.error.HTTPError("https://api.groq.com/openai/v1/chat/completions", 502, "Bad Gateway", None, None),
            urllib.error.HTTPError("https://api.groq.com/openai/v1/chat/completions", 502, "Bad Gateway", None, None),
        ]
        with self.assertRaises(LLMAPIError) as ctx:
            call_openai_compatible("Complex text.", api_key="gsk_test", max_retries=2, base_delay=1.0, max_delay=5.0)
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.0, 2.0])

    @patch("llm_simplifier.time.sleep")
    @patch("urllib.request.urlopen")
    def test_call_openai_compatible_does_not_retry_401_403_404(self, mock_urlopen, mock_sleep):
        import io
        import urllib.error
        from llm_simplifier import call_openai_compatible, LLMAPIError

        for code in (401, 403, 404):
            mock_urlopen.reset_mock()
            mock_sleep.reset_mock()
            mock_urlopen.side_effect = urllib.error.HTTPError(
                "https://api.groq.com/openai/v1/chat/completions",
                code,
                "Error",
                None,
                io.BytesIO(b'{"error": {"message": "Fatal client error"}}'),
            )
            with self.assertRaises(LLMAPIError) as ctx:
                call_openai_compatible("Complex text.", api_key="gsk_test", max_retries=2)
            self.assertEqual(ctx.exception.status_code, code)
            self.assertIn("Fatal client error", ctx.exception.detail)
            self.assertEqual(mock_urlopen.call_count, 1)
            mock_sleep.assert_not_called()

    @patch("llm_simplifier.call_openai_compatible")
    def test_simplify_with_llm_groq_429_fallback_only_when_unpinned(self, mock_call):
        from llm_simplifier import simplify_with_llm, LLMAPIError, GROQ_DEFAULT_MODELS

        # Unpinned: 429 on first model falls through to second model
        mock_call.side_effect = [
            LLMAPIError("HTTP 429 rate_limit_exceeded", status_code=429, detail="Rate limit"),
            "Fallback Groq output.",
        ]
        out = simplify_with_llm("Complex input.", provider="groq", api_key="gsk_test", model="default")
        self.assertEqual(out, "Fallback Groq output.")
        self.assertEqual(
            [c.kwargs["model"] for c in mock_call.call_args_list],
            [GROQ_DEFAULT_MODELS[0], GROQ_DEFAULT_MODELS[1]],
        )

        # Pinned: 429 on pinned model raises immediately without falling back
        mock_call.reset_mock()
        mock_call.side_effect = LLMAPIError("HTTP 429 rate_limit_exceeded", status_code=429, detail="Rate limit")
        with self.assertRaises(LLMAPIError):
            simplify_with_llm(
                "Complex input.",
                provider="groq",
                api_key="gsk_test",
                model="llama-3.3-70b-versatile",
            )
        mock_call.assert_called_once()

    @patch("llm_simplifier.call_openai_compatible")
    def test_simplify_packed_batch_with_llm_json_and_missing_index_fallback(self, mock_call):
        from llm_simplifier import simplify_packed_batch_with_llm, clear_simplification_cache
        clear_simplification_cache()

        # First call returns JSON missing index "1"; fallback fills index "1"
        mock_call.side_effect = [
            '```json\n{"0": "Short zero.", "2": "Short two."}\n```',
            "Short one.",
        ]
        out = simplify_packed_batch_with_llm(
            ["Para zero complex.", "Para one complex.", "Para two complex."],
            provider="groq",
            api_key="gsk_test",
            level="ultra_easy",
            speed="fast",
        )
        self.assertEqual(out, ["Short zero.", "Short one.", "Short two."])
        self.assertEqual(mock_call.call_count, 2)
        self.assertEqual(mock_call.call_args_list[0].kwargs["model"], "llama-3.1-8b-instant")

    @patch("llm_simplifier.call_openai_compatible")
    def test_speed_fast_routes_to_llama_8b_instant_on_groq(self, mock_call):
        from llm_simplifier import simplify_with_llm, clear_simplification_cache
        clear_simplification_cache()
        mock_call.return_value = "Fast simple output."

        simplify_with_llm("Some complex text.", provider="groq", api_key="gsk_test", speed="fast")
        self.assertEqual(mock_call.call_args.kwargs["model"], "llama-3.1-8b-instant")

        mock_call.reset_mock()
        simplify_with_llm("Some complex text.", provider="groq", api_key="gsk_test", speed="standard")
        self.assertEqual(mock_call.call_args.kwargs["model"], "llama-3.3-70b-versatile")

    @patch("hybrid_engine.simplify_with_llm")
    def test_ultra_easy_level_bypasses_meaning_check_rejection(self, mock_llm):
        orig = "In 1998, Stanford researchers Dr. Jane Smith and Dr. Alan Lee measured 42.5% variance."
        # Ultra-short summary drops date, names, and exact decimal percentage
        mock_llm.return_value = "Scientists saw big changes in tests."

        res = simplify_hybrid(orig, mode="hybrid", level="ultra_easy", speed="fast")
        self.assertEqual(res["selected_engine"], "llm")
        self.assertFalse(res["fallback_used"])
        self.assertIsNone(res["meaning_check"])
        self.assertEqual(res["simplified_text"], "Scientists saw big changes in tests.")

    @patch("llm_simplifier.call_openai_compatible")
    def test_lru_cache_hits_and_clear(self, mock_call):
        from llm_simplifier import simplify_with_llm, clear_simplification_cache
        clear_simplification_cache()
        mock_call.return_value = "Cached simple sentence."

        out1 = simplify_with_llm("Repeated complex paragraph.", provider="groq", api_key="gsk_test", level="ultra_easy", speed="fast")
        out2 = simplify_with_llm("Repeated   complex paragraph.", provider="groq", api_key="gsk_test", level="ultra_easy", speed="fast")
        self.assertEqual(out1, "Cached simple sentence.")
        self.assertEqual(out2, "Cached simple sentence.")
        self.assertEqual(mock_call.call_count, 1)

        clear_simplification_cache()
        simplify_with_llm("Repeated complex paragraph.", provider="groq", api_key="gsk_test", level="ultra_easy", speed="fast")
        self.assertEqual(mock_call.call_count, 2)

    @patch("llm_simplifier.call_openai_compatible")
    def test_simplify_with_llm_groq_fails_fast_on_explicit_non_404_429_status(self, mock_call):
        """Explicit 401/400/500 status_code fails fast without rotating models even if body contains '404'/'429'."""
        from llm_simplifier import simplify_with_llm, LLMAPIError, GROQ_DEFAULT_MODELS, clear_simplification_cache

        clear_simplification_cache()
        for code, msg in (
            (401, "HTTP 401: key_404_revoked"),
            (500, "HTTP 500: internal shard 429 down"),
            (400, "HTTP 400: invalid param rate_limit_mode"),
        ):
            mock_call.reset_mock()
            mock_call.side_effect = LLMAPIError(msg, status_code=code, detail=msg)
            with self.assertRaises(LLMAPIError):
                simplify_with_llm("Complex input.", provider="groq", api_key="gsk_test")
            mock_call.assert_called_once()

        # When status_code is None, string heuristics still allow rotation on unpinned Groq models
        mock_call.reset_mock()
        mock_call.side_effect = [
            LLMAPIError("model_not_found 404", status_code=None, detail="model_not_found"),
            "Rotated output.",
        ]
        out = simplify_with_llm("Complex input.", provider="groq", api_key="gsk_test")
        self.assertEqual(out, "Rotated output.")
        self.assertEqual(
            [c.kwargs["model"] for c in mock_call.call_args_list],
            [GROQ_DEFAULT_MODELS[0], GROQ_DEFAULT_MODELS[1]],
        )

    @patch("urllib.request.urlopen")
    def test_provider_empty_or_null_responses_raise_502_errors(self, mock_urlopen):
        """call_openai_compatible, call_anthropic, and simplify_with_gemini reject null/empty outputs with 502."""
        import json
        from llm_simplifier import call_openai_compatible, call_anthropic, LLMAPIError

        for bad_openai_body in (
            {"choices": []},
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": "   \n  "}}]},
        ):
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(bad_openai_body).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            mock_urlopen.return_value = mock_resp
            with self.assertRaises(LLMAPIError) as ctx:
                call_openai_compatible("Complex text.", api_key="sk_test", max_retries=0)
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertTrue(len(ctx.exception.detail) > 0)

        for bad_anthropic_body in (
            {"content": []},
            {"content": [{"type": "text", "text": "   "}]},
        ):
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(bad_anthropic_body).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            mock_urlopen.return_value = mock_resp
            with self.assertRaises(LLMAPIError) as ctx:
                call_anthropic("Complex text.", api_key="ak_test")
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertTrue(len(ctx.exception.detail) > 0)

        for bad_gemini_text in (None, "", "   "):
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = bad_gemini_text
            mock_client.models.generate_content.return_value = mock_resp
            with self.assertRaises(GeminiAPIError) as ctx:
                simplify_with_gemini("Complex text.", client=mock_client)
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertTrue(len(ctx.exception.detail) > 0)

    @patch("llm_simplifier.time.sleep")
    @patch("urllib.request.urlopen")
    def test_call_openai_compatible_closes_http_error_without_resource_warning(self, mock_urlopen, mock_sleep):
        """_read_http_error_body closes HTTPError streams so zero ResourceWarnings are emitted."""
        import gc
        import io
        import urllib.error
        import warnings
        from llm_simplifier import call_openai_compatible, LLMAPIError

        err_fp = io.BytesIO(b'{"error": {"message": "Model not found"}}')
        http_err = urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            404,
            "Not Found",
            None,
            err_fp,
        )
        mock_urlopen.side_effect = http_err

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            with self.assertRaises(LLMAPIError) as ctx:
                call_openai_compatible("Complex text.", api_key="gsk_test", max_retries=0)
            self.assertEqual(ctx.exception.status_code, 404)
            self.assertTrue(err_fp.closed)
            del http_err
            gc.collect()

        rw = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(rw, [], f"Unexpected ResourceWarnings: {[str(w.message) for w in rw]}")

    @patch("llm_simplifier.call_openai_compatible")
    def test_packed_json_raw_decode_with_trailing_braces_and_fast_fallback_order(self, mock_call):
        """_parse_packed_json_response handles trailing commentary with braces and speed='fast' falls back to gpt-oss-20b before 70b."""
        from llm_simplifier import _parse_packed_json_response, simplify_with_llm, LLMAPIError, clear_simplification_cache

        parsed = _parse_packed_json_response(
            'Here is the output:\n{"0": "Short zero.", "1": "Short one."}\nNote: {extra commentary}',
            2,
        )
        self.assertEqual(parsed, {0: "Short zero.", 1: "Short one."})

        clear_simplification_cache()
        mock_call.side_effect = [
            LLMAPIError("HTTP 404 model_not_found", status_code=404, detail="Not found"),
            "Fast fallback output.",
        ]
        out = simplify_with_llm("Complex input.", provider="groq", api_key="gsk_test", speed="fast")
        self.assertEqual(out, "Fast fallback output.")
        self.assertEqual(
            [c.kwargs["model"] for c in mock_call.call_args_list],
            ["llama-3.1-8b-instant", "openai/gpt-oss-20b"],
        )

    @patch("llm_simplifier.call_openai_compatible")
    def test_lru_cache_isolates_different_api_keys_and_base_urls(self, mock_call):
        """LRU cache keys isolate different api_key credentials and OPENAI_BASE_URL endpoints."""
        import os
        from llm_simplifier import simplify_with_llm, clear_simplification_cache

        clear_simplification_cache()
        mock_call.side_effect = ["Result key 1.", "Result key 2.", "Result url 2."]

        r1 = simplify_with_llm("Same text.", provider="openai", api_key="sk_1", level="ultra_easy", speed="fast")
        r2 = simplify_with_llm("Same text.", provider="openai", api_key="sk_2", level="ultra_easy", speed="fast")
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://127.0.0.1:9999/v1"}):
            r3 = simplify_with_llm("Same text.", provider="openai", api_key="sk_1", level="ultra_easy", speed="fast")

        self.assertEqual(r1, "Result key 1.")
        self.assertEqual(r2, "Result key 2.")
        self.assertEqual(r3, "Result url 2.")
        self.assertEqual(mock_call.call_count, 3)


if __name__ == "__main__":
    unittest.main()
