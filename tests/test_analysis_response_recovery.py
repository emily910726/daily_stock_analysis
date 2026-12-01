"""Offline response shapes and rate-limit diagnostics from stock analysis."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.analyzer import GeminiAnalyzer, _AllModelsFailedError, _is_rate_limit_error
from src.config import Config


class TestAnalysisResponseRecovery(unittest.TestCase):
    def setUp(self):
        self.analyzer = GeminiAnalyzer.__new__(GeminiAnalyzer)
        self.analyzer._router = None
        self.analyzer._litellm_available = True
        self.analyzer._config_override = SimpleNamespace(generation_backend="litellm")

    def test_extract_usable_analysis_candidate(self):
        cases = [
            (
                '{"stock_name":"QQQ","sentiment_score":56,"trend_prediction":"震荡","dashboard":{}}'
                "\nThe analysis above reflects the available data.",
                {"stock_name": "QQQ", "sentiment_score": 56, "trend_prediction": "震荡", "dashboard": {}},
            ),
            (
                'Here is the report:\n```json\n{"sentiment_score":56}\n```\nEnd of report.',
                {"sentiment_score": 56},
            ),
            (
                '{"stock_name":"SMH","sentiment_score":"unknown"} {"sentiment_score":56}',
                {"sentiment_score": 56},
            ),
            (
                '{"sentiment_score":80,"stock_name":"A much longer name for the first fund"} '
                '{"sentiment_score":56,"trend_prediction":"震荡"}',
                {"sentiment_score": 56, "trend_prediction": "震荡"},
            ),
            (
                '{"sentiment_score":80} {"sentiment_score":56,"stock_name":"SMH"}',
                {"sentiment_score": 56, "stock_name": "SMH"},
            ),
            ('{"sentiment_score":56,} Additional context.', {"sentiment_score": 56}),
            (
                '```json\n{"stock_name":"SMH"}\n```\n'
                '```json\n{"sentiment_score":56}\n```\n'
                '```json\n{"sentiment_score":80,"trend_prediction":"看多"}\n```',
                {"sentiment_score": 56},
            ),
        ]
        for response, expected in cases:
            with self.subTest(response=response):
                _, data = self.analyzer._extract_analysis_json_object(response)
                self.assertEqual(data, expected)

    def test_extract_rejects_unusable_responses(self):
        cases = [
            ("No analysis available", "invalid_json"),
            ("", "empty_response"),
            ('Draft: {"stock_name":"QQQ"} {"sentiment_score":"unknown"}', "ambiguous_json"),
            ('```json\n{"stock_name":"QQQ"}\n```', "ambiguous_json"),
        ]
        for response, reason in cases:
            with self.subTest(response=response), self.assertRaisesRegex(ValueError, reason):
                self.analyzer._extract_analysis_json_object(response)

    def test_is_rate_limit_error(self):
        cases = [
            ({"last_error_message": "RateLimitError"}, True),
            ({"last_error_code": "RATE_LIMIT"}, True),
            ({"last_error_code": 429}, True),
            ({"last_error_message": "Too Many Requests"}, True),
            ({"last_error_type": "NativeRateLimitError"}, True),
            ({"last_error_type": "RateLimitError"}, True),
            ({"last_error_message": "invalid_json"}, False),
            ({"last_error_message": "LLM returned empty response"}, False),
            ({"last_error_message": "RateLimitError", "last_response_text": "invalid JSON"}, False),
            (
                {
                    "last_error_message": (
                        "Rate limit exceeded: free-models-per-day. "
                        "Add 10 credits to unlock 1000 free model requests per day"
                    )
                },
                False,
            ),
            ({"last_error_message": "RateLimitError: free-models-per-day"}, False),
            ({"last_error_message": "RateLimitError: Provider returned error"}, True),
        ]
        for details, expected in cases:
            with self.subTest(details=details):
                error = _AllModelsFailedError("all models failed", **details)
                self.assertIs(_is_rate_limit_error(error), expected)

    def test_analyze_retries_rate_limited_model_chain_once(self):
        self.analyzer._config_override = Config(
            gemini_request_delay=0,
            litellm_model="provider/primary-model",
            report_integrity_enabled=False,
        )
        limited = _AllModelsFailedError("model chain exhausted", last_error_type="NativeRateLimitError")
        empty = _AllModelsFailedError("empty response", last_error_message="LLM returned empty response")
        response = ('{"sentiment_score": 56} trailing commentary', "provider/primary-model", {})
        for outcomes, retries, success in (
            ([limited, response], 1, True),
            ([limited, limited], 1, False),
            ([empty], 0, False),
        ):
            with self.subTest(outcomes=outcomes):
                with (
                    patch.object(self.analyzer, "is_available", return_value=True),
                    patch.object(self.analyzer, "_get_analysis_system_prompt", return_value="system"),
                    patch.object(self.analyzer, "_format_prompt", return_value="prompt"),
                    patch.object(self.analyzer, "_call_litellm", side_effect=outcomes) as call,
                    patch.object(self.analyzer, "_build_market_snapshot", return_value={}),
                    patch("src.analyzer.time.sleep") as sleep,
                    patch("src.analyzer.persist_llm_usage"),
                ):
                    result = self.analyzer.analyze({"code": "XMET.AX", "stock_name": "Fixture"})

                self.assertEqual(call.call_count, 1 + retries)
                if retries:
                    sleep.assert_called_once_with(60.0)
                    self.assertEqual(call.call_args_list[0], call.call_args_list[1])
                else:
                    sleep.assert_not_called()
                self.assertIs(result.success, success)
                if success:
                    self.assertEqual(result.sentiment_score, 56)
                else:
                    self.assertIn(str(outcomes[-1]), result.error_message)
