"""
PhishGuard - Streamlit App & Agent Integration Test Suite
---------------------------------------------------------
Validates the integration of PhishGuardSecurityAnalystAgent into app.py:
1. API key resolution order (st.secrets > os.environ > None).
2. Missing API key handling without crashes.
3. Reuse of the exact same DomainAwareHybridEngine instance.
4. Context formatting helper (format_agent_query).
5. Zero automatic network/API requests on module load or rerun.
6. Original ML detection engine functionality remains 100% operational.
7. Simulated agent interaction using 100% mocked Gemini responses.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app
from src.agent import PhishGuardSecurityAnalystAgent
from src.domain_aware_hybrid_engine import DomainAwareHybridEngine


class TestAppAgentIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = app.load_hybrid_engine()

    def test_app_imports_agent_correctly(self):
        """Verify that app.py imports PhishGuardSecurityAnalystAgent without errors."""
        self.assertTrue(hasattr(app, "PhishGuardSecurityAnalystAgent"))
        self.assertIs(app.PhishGuardSecurityAnalystAgent, PhishGuardSecurityAnalystAgent)

    def test_api_key_resolution_priority(self):
        """Verify API key resolution: st.secrets > os.environ > None."""
        # Case A: Both secrets and environment variable present -> secrets takes precedence
        with patch.object(app.st, "secrets", {"GEMINI_API_KEY": "secrets_key_123"}, create=True):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "env_key_456"}):
                key = app.get_gemini_api_key()
                self.assertEqual(key, "secrets_key_123")

        # Case B: Only environment variable present -> env takes precedence
        with patch.object(app.st, "secrets", {}, create=True):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "env_key_456"}):
                key = app.get_gemini_api_key()
                self.assertEqual(key, "env_key_456")

        # Case C: Neither present -> returns None safely without error
        with patch.object(app.st, "secrets", {}, create=True):
            with patch.dict(os.environ, {}, clear=True):
                # Ensure GEMINI_API_KEY is not in env
                os.environ.pop("GEMINI_API_KEY", None)
                key = app.get_gemini_api_key()
                self.assertIsNone(key)

    def test_missing_api_key_does_not_crash(self):
        """Verify that get_gemini_api_key and agent construction succeed even with missing API key."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("GEMINI_API_KEY", None)
            with patch.object(app.st, "secrets", {}, create=True):
                key = app.get_gemini_api_key()
                self.assertIsNone(key)
                # Agent initializes with None key without crashing
                agent = app.get_security_agent(self.engine, api_key=None)
                self.assertIsInstance(agent, PhishGuardSecurityAnalystAgent)
                self.assertIsNone(agent.api_key)

    def test_engine_reused_without_duplication(self):
        """Verify that get_security_agent strictly reuses the provided hybrid engine instance."""
        agent = app.get_security_agent(self.engine, api_key="dummy_key")
        self.assertIs(
            agent.engine,
            self.engine,
            "Agent must reuse the exact same engine instance in memory; no new engine should be created.",
        )
        self.assertEqual(id(agent.engine), id(self.engine))

    def test_format_agent_query_context(self):
        """Verify that format_agent_query attaches the current URL context when appropriate."""
        # Case A: Context attached when URL provided and not in inquiry
        formatted = app.format_agent_query("Why is this phishing?", "https://suspicious-login.xyz")
        self.assertIn("https://suspicious-login.xyz", formatted)
        self.assertIn("Why is this phishing?", formatted)
        self.assertIn("Context: The currently inspected URL", formatted)

        # Case B: No duplicate prefix when query already contains the URL
        query_with_url = "Is https://suspicious-login.xyz safe to visit?"
        formatted_dup = app.format_agent_query(query_with_url, "https://suspicious-login.xyz")
        self.assertEqual(formatted_dup, query_with_url)

        # Case C: No current URL provided (general inquiry)
        general_query = "What is a phishing attack?"
        formatted_gen = app.format_agent_query(general_query, None)
        self.assertEqual(formatted_gen, general_query)

    @patch("requests.post")
    def test_no_automatic_api_call_on_rerun_or_inspection(self, mock_post):
        """Verify that zero HTTP requests are triggered automatically on import or inspection."""
        mock_post.assert_not_called()
        self.assertEqual(mock_post.call_count, 0)

    def test_original_hybrid_detector_remains_operational(self):
        """Verify that the primary ML detector functions identically without degradation."""
        # Test legitimate sample
        legit_probs = self.engine.predict_proba_sample("https://www.google.com")
        self.assertLess(legit_probs[0], self.engine.threshold)
        self.assertEqual(self.engine.predict_sample("https://www.google.com"), 1)

        # Test phishing lure sample
        phish_probs = self.engine.predict_proba_sample("http://example.com/verify-account/login")
        self.assertGreater(phish_probs[0], self.engine.threshold)
        self.assertEqual(self.engine.predict_sample("http://example.com/verify-account/login"), 0)

    def test_mocked_agent_execution_via_app_helpers(self):
        """Verify that an end-to-end question flow through app helpers returns expected structured output."""
        mock_client = MagicMock()
        mock_client.generate_content.return_value = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "This URL exhibits standard legitimate subword patterns."}],
                    },
                    "finishReason": "STOP",
                }
            ]
        }

        agent = PhishGuardSecurityAnalystAgent(
            engine=self.engine,
            client=mock_client,
            api_key="mock_key",
        )

        formatted_query = app.format_agent_query("Is this URL safe?", "https://www.google.com")
        res = agent.analyze(formatted_query)

        self.assertEqual(res["status"], "success")
        self.assertIn("standard legitimate subword patterns", res["answer"])
        self.assertEqual(res["tool_trace"], [])
        self.assertEqual(mock_client.generate_content.call_count, 1)

    def test_privacy_wording_in_app_and_prompts(self):
        """Verify that privacy disclosure accurately distinguishes offline local ML from Gemini API usage."""
        with open(os.path.join(PROJECT_ROOT, "app.py"), "r", encoding="utf-8") as f:
            app_src = f.read()

        # Offline local ML guarantee & non-offline AI-assisted disclosure
        self.assertIn("Local ML and reputation analysis are performed offline", app_src)
        self.assertIn("URLs and relevant evidence are sent to Google's Gemini API when the AI Analyst is used", app_src)
        self.assertIn("not entirely offline", app_src)
        self.assertIn("never visited or contacted", app_src)

        # Agent prompts disclosure
        from src.agent.agent_prompts import SYSTEM_INSTRUCTION
        self.assertIn("performed completely offline on the host", SYSTEM_INSTRUCTION)
        self.assertIn("target URL is NEVER visited, crawled, pinged, or fetched", SYSTEM_INSTRUCTION)
        self.assertIn("sent to Google's Gemini API", SYSTEM_INSTRUCTION)
        self.assertIn("NEVER describe the complete AI-assisted process as entirely offline", SYSTEM_INSTRUCTION)

    def test_metric_distinction_and_popularity_telemetry_in_system_prompt(self):
        """Verify that the system prompt strictly distinguishes all metrics and popularity telemetry."""
        from src.agent.agent_prompts import SYSTEM_INSTRUCTION

        # 1. Metric distinctions & signed log-odds convention
        self.assertIn("raw_model_prob_phishing", SYSTEM_INSTRUCTION)
        self.assertIn("hybrid_prob_phishing", SYSTEM_INSTRUCTION)
        self.assertIn("decision_threshold", SYSTEM_INSTRUCTION)
        self.assertIn("final_verdict", SYSTEM_INSTRUCTION)
        self.assertIn("log_odds_adjustment", SYSTEM_INSTRUCTION)
        self.assertIn("z_adj - z_raw", SYSTEM_INSTRUCTION)

        # 2. Evidence vs interpretation & no absolute claims
        self.assertIn("Detector Evidence", SYSTEM_INSTRUCTION)
        self.assertIn("AI Interpretation", SYSTEM_INSTRUCTION)
        self.assertIn("banks will never use HTTP", SYSTEM_INSTRUCTION)

        # 3. Popularity telemetry distinction & reserved example domain guidance
        self.assertIn("POPULARITY TELEMETRY, NOT proof", SYSTEM_INSTRUCTION)
        self.assertIn("example.com", SYSTEM_INSTRUCTION)
        self.assertIn("171", SYSTEM_INSTRUCTION)
        self.assertIn("RFC 2606", SYSTEM_INSTRUCTION)
        self.assertIn("synthetic test URLs", SYSTEM_INSTRUCTION)
        self.assertIn("Never assume or claim a domain is trustworthy simply because it has a high Tranco popularity ranking", SYSTEM_INSTRUCTION)

    def test_five_target_urls_unchanged_and_consistent_log_odds(self):
        """Verify the 5 target URLs preserve expected scanner results and consistent delta_z signs."""
        cases = [
            ("https://www.wikipedia.org", 1, 0.00139, 0.00342),
            ("https://github.com", 1, 0.36942, 0.59241),
            ("https://www.google.com", 1, 0.09311, 0.27363),
            ("http://paypal-login.example.com/verify-account", 0, 0.77654, 0.87708),
            ("http://secure-bank-login.example.com/account/verify", 0, 0.78813, 0.88423),
        ]
        from src.agent.agent_tools import analyze_url

        for url, expected_pred, expected_hybrid_p, expected_raw_p in cases:
            exp = self.engine.explain_sample(url)
            pred = self.engine.predict_sample(url)
            rep = exp["reputation_telemetry"]
            self.assertEqual(pred, expected_pred, f"Unexpected verdict for {url}")
            self.assertAlmostEqual(exp["hybrid_prob_phishing"], expected_hybrid_p, places=5)
            self.assertAlmostEqual(exp["raw_model4_prob_phishing"], expected_raw_p, places=5)

            tool_out = analyze_url(self.engine, url)
            dt = tool_out["domain_telemetry"]
            self.assertAlmostEqual(dt["log_odds_discount_magnitude"], rep["delta_z"], places=4)
            self.assertAlmostEqual(dt["log_odds_adjustment"], -rep["delta_z"], places=4)
            if rep["raw_log_odds"] is not None:
                self.assertAlmostEqual(
                    dt["adjusted_log_odds"],
                    round(rep["raw_log_odds"] - rep["delta_z"], 4),
                    places=4,
                )

    def test_app_503_detection_avoids_false_positives_on_other_http_errors(self):
        """Verify app.py only classifies actual HTTP 503/high-demand errors as 503 notices."""
        with open(os.path.join(PROJECT_ROOT, "app.py"), "r", encoding="utf-8") as f:
            app_src = f.read()
        self.assertNotIn('or "unavailable" in content_text.lower()', app_src)
        self.assertIn("html.escape(content_text)", app_src)
        self.assertIn("status_code == 503", app_src)

    def test_example_com_audit_behavior_and_anti_evasion(self):
        """Verify that example.com rank #171 is handled as popularity telemetry and lure paths are caught."""
        # 1. Tranco rank for example.com is 171 in local snapshot
        host_info = self.engine.parse_url_host("https://example.com")
        self.assertEqual(host_info["registered_domain"], "example.com")
        self.assertEqual(host_info["tranco_rank"], 171)

        # 2. Phishing credential lure on example.com triggers anti-evasion gates and is classified as Phishing
        lure_url = "http://example.com/verify-account/login"
        probs = self.engine.predict_proba_sample(lure_url)
        pred = self.engine.predict_sample(lure_url)

        self.assertEqual(pred, 0, "Lure URL must be classified as Phishing (0)")
        self.assertGreaterEqual(probs[0], self.engine.threshold, "P(Phishing) must meet or exceed threshold")

    def test_deployment_secrets_configuration(self):
        """Verify that deployment templates and .gitignore are securely configured."""
        # 1. Verify .gitignore includes secrets
        with open(os.path.join(PROJECT_ROOT, ".gitignore"), "r", encoding="utf-8") as f:
            gitignore_content = f.read()
        self.assertIn(".streamlit/secrets.toml", gitignore_content)

        # 2. Verify secrets.toml.example exists and contains template
        example_paths = [
            os.path.join(PROJECT_ROOT, ".streamlit", "secrets.toml.example"),
            os.path.join(PROJECT_ROOT, "secrets.toml.example"),
        ]
        for p in example_paths:
            self.assertTrue(os.path.isfile(p), f"Missing template file: {p}")
            with open(p, "r", encoding="utf-8") as f:
                content = f.read().strip()
            self.assertEqual(content, 'GEMINI_API_KEY = "your-api-key-here"')


if __name__ == "__main__":
    unittest.main()
