"""
PhishGuard - AI Security Analyst Agent Tools Test Suite
-------------------------------------------------------
Verifies:
1. URL syntax validation and scheme/hostname checks.
2. analyze_url() tool invocation with mock and real hybrid engines.
3. inspect_domain() tool invocation with mock and real hybrid engines.
4. Graceful handling of invalid URLs, missing hosts, and invalid engines.
5. Strict JSON serializability of all outputs.
6. Non-prejudicial handling of unranked domains.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import MagicMock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.agent.agent_tools import analyze_url, inspect_domain, validate_url
from src.domain_aware_hybrid_engine import DomainAwareHybridEngine

CHAR_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "experimental", "model_char_ngram.json")
TRANCO_PATH = os.path.join(PROJECT_ROOT, "data", "reputation", "tranco_top100k.json")


class TestAgentTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load real hybrid engine if artifacts exist for integration testing."""
        cls.has_real_artifacts = os.path.isfile(CHAR_MODEL_PATH) and os.path.isfile(TRANCO_PATH)
        if cls.has_real_artifacts:
            cls.real_engine = DomainAwareHybridEngine(
                char_model_path=CHAR_MODEL_PATH,
                tranco_snapshot_path=TRANCO_PATH,
                alpha=1.3,
                threshold=0.55,
                enable_http_bare_discount=True,
            )
        else:
            cls.real_engine = None

    def test_validate_url_valid_and_invalid(self):
        """Test URL validation across valid and invalid inputs."""
        valid_cases = [
            ("https://google.com", "https://google.com"),
            ("http://docs.python.org/3/library/urllib.html", "http://docs.python.org/3/library/urllib.html"),
            ("https://sub.domain.co.uk:8080/path?q=1#frag", "https://sub.domain.co.uk:8080/path?q=1#frag"),
            ("   https://example.com/login   ", "https://example.com/login"),
        ]
        for raw, expected_clean in valid_cases:
            is_valid, err, cleaned = validate_url(raw)
            self.assertTrue(is_valid, f"Should be valid: {raw}")
            self.assertEqual(err, "")
            self.assertEqual(cleaned, expected_clean)

        invalid_cases = [
            (None, "URL must be a string"),
            (12345, "URL must be a string"),
            ("", "URL cannot be empty or whitespace"),
            ("   ", "URL cannot be empty or whitespace"),
            ("ftp://ftp.example.com/file.zip", "Invalid URL scheme 'ftp'"),
            ("javascript:alert(1)", "Invalid URL scheme 'javascript'"),
            ("file:///C:/test.txt", "Invalid URL scheme 'file'"),
            ("http://", "URL does not contain a valid hostname"),
            ("https://   ", "URL does not contain a valid hostname"),
            ("https:///only-path", "URL does not contain a valid hostname"),
        ]
        for bad_input, expected_sub in invalid_cases:
            is_valid, err, _ = validate_url(bad_input)
            self.assertFalse(is_valid, f"Should be invalid: {bad_input}")
            self.assertIn(expected_sub, err)

    def test_analyze_url_with_mock_engine(self):
        """Verify analyze_url delegates properly to engine.explain_sample without recalculating."""
        mock_engine = MagicMock()
        mock_engine.explain_sample.return_value = {
            "url": "https://example.com/login",
            "final_prediction": "Phishing",
            "hybrid_prob_phishing": 0.725,
            "hybrid_prob_legitimate": 0.275,
            "raw_model4_prob_phishing": 0.810,
            "raw_model4_prediction": "Phishing",
            "decision_threshold": 0.55,
            "reputation_telemetry": {
                "host_info": {
                    "registered_domain": "example.com",
                    "canonical_host": "example.com",
                    "tranco_rank": None,
                    "is_multi_tenant": False,
                    "is_shared_platform": False,
                    "is_verified_host": False,
                    "is_ip": False,
                    "reputation_applicable": False,
                },
                "delta_z": 0.0,
                "adjustment_reasons": [],
            },
            "top_phishing_subwords": [("login", 0.35), ("$log", 0.28)],
            "top_legitimate_subwords": [("com", -0.05)],
        }

        result = analyze_url(mock_engine, "https://example.com/login")
        mock_engine.explain_sample.assert_called_once_with("https://example.com/login")

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["final_verdict"], "Phishing")
        self.assertEqual(result["hybrid_prob_phishing"], 0.725)
        self.assertEqual(result["hybrid_prob_legitimate"], 0.275)
        self.assertEqual(result["raw_model_prob_phishing"], 0.810)
        self.assertEqual(result["decision_threshold"], 0.55)
        self.assertEqual(len(result["top_phishing_subwords"]), 2)
        self.assertEqual(result["top_phishing_subwords"][0]["subword"], "login")
        self.assertAlmostEqual(result["top_phishing_subwords"][0]["weight_contribution"], 0.35)

    def test_inspect_domain_with_mock_engine(self):
        """Verify inspect_domain delegates properly to engine.parse_url_host."""
        mock_engine = MagicMock()
        mock_engine.parse_url_host.return_value = {
            "raw_host": "metmask.godaddysites.com",
            "canonical_host": "metmask.godaddysites.com",
            "registered_domain": "metmask.godaddysites.com",
            "scheme": "http",
            "path": "/",
            "query": "",
            "is_ip": False,
            "is_multi_tenant": True,
            "is_shared_platform": False,
            "is_verified_host": False,
            "tranco_rank": None,
            "reputation_applicable": False,
        }

        result = inspect_domain(mock_engine, "http://metmask.godaddysites.com")
        mock_engine.parse_url_host.assert_called_once_with("http://metmask.godaddysites.com")

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["canonical_host"], "metmask.godaddysites.com")
        self.assertTrue(result["is_multi_tenant"])
        self.assertIsNone(result["tranco_rank"])
        self.assertFalse(result["reputation_applicable"])
        self.assertIn("Multi-tenant hosting or site-builder", result["reputation_context"])

    def test_unranked_domain_explanation_neutrality(self):
        """Verify inspect_domain does not brand an unranked domain as automatically malicious."""
        mock_engine = MagicMock()
        mock_engine.parse_url_host.return_value = {
            "raw_host": "local-bakery.org",
            "canonical_host": "local-bakery.org",
            "registered_domain": "local-bakery.org",
            "scheme": "https",
            "path": "/",
            "query": "",
            "is_ip": False,
            "is_multi_tenant": False,
            "is_shared_platform": False,
            "is_verified_host": False,
            "tranco_rank": None,
            "reputation_applicable": False,
        }

        result = inspect_domain(mock_engine, "https://local-bakery.org/")
        self.assertEqual(result["status"], "success")
        self.assertIsNone(result["tranco_rank"])
        self.assertIn("not ranked in the Tranco Top-100k", result["reputation_context"])
        self.assertIn("does not imply malicious intent", result["reputation_context"])

    def test_error_handling_invalid_inputs(self):
        """Verify graceful error reporting on invalid URLs and engines without raising unhandled exceptions."""
        mock_engine = MagicMock()
        for bad_url in ["", "   ", "javascript:void(0)", "ftp://bad.com", "http://"]:
            res_analyze = analyze_url(mock_engine, bad_url)
            self.assertEqual(res_analyze["status"], "error")
            self.assertEqual(res_analyze["error_type"], "invalid_url")
            self.assertIn("message", res_analyze)

            res_inspect = inspect_domain(mock_engine, bad_url)
            self.assertEqual(res_inspect["status"], "error")
            self.assertEqual(res_inspect["error_type"], "invalid_url")
            self.assertIn("message", res_inspect)

        # Invalid engine
        for bad_engine in [None, "string_engine", 12345]:
            res = analyze_url(bad_engine, "https://google.com")
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["error_type"], "invalid_engine")

            res_dom = inspect_domain(bad_engine, "https://google.com")
            self.assertEqual(res_dom["status"], "error")
            self.assertEqual(res_dom["error_type"], "invalid_engine")

    def test_json_serialization_all_outputs(self):
        """Verify that every tool result is strictly JSON serializable."""
        mock_engine = MagicMock()
        mock_engine.explain_sample.return_value = {
            "url": "https://docs.python.org/3/library/urllib.html",
            "final_prediction": "Legitimate",
            "hybrid_prob_phishing": 0.5317,
            "hybrid_prob_legitimate": 0.4683,
            "raw_model4_prob_phishing": 0.6874,
            "raw_model4_prediction": "Phishing",
            "decision_threshold": 0.55,
            "reputation_telemetry": {
                "host_info": {
                    "registered_domain": "python.org",
                    "canonical_host": "docs.python.org",
                    "tranco_rank": 761,
                    "is_multi_tenant": False,
                    "is_shared_platform": False,
                    "is_verified_host": False,
                    "is_ip": False,
                    "reputation_applicable": True,
                },
                "delta_z": 0.5508,
                "adjustment_reasons": ["tranco_rank_761_discount(-0.5508)"],
            },
            "top_phishing_subwords": [("url", 0.0454), ("html", 0.0382)],
            "top_legitimate_subwords": [("python", -0.1200)],
        }
        mock_engine.parse_url_host.return_value = {
            "raw_host": "docs.python.org",
            "canonical_host": "docs.python.org",
            "registered_domain": "python.org",
            "scheme": "https",
            "path": "/3/library/urllib.html",
            "query": "",
            "is_ip": False,
            "is_multi_tenant": False,
            "is_shared_platform": False,
            "is_verified_host": False,
            "tranco_rank": 761,
            "reputation_applicable": True,
        }

        # Successful tool responses
        out_analyze = analyze_url(mock_engine, "https://docs.python.org/3/library/urllib.html")
        out_inspect = inspect_domain(mock_engine, "https://docs.python.org/3/library/urllib.html")

        # Error responses
        out_err = analyze_url(mock_engine, "invalid-url")

        for payload in [out_analyze, out_inspect, out_err]:
            try:
                dumped = json.dumps(payload)
                self.assertIsInstance(dumped, str)
                loaded = json.loads(dumped)
                self.assertEqual(loaded, payload)
            except Exception as exc:
                self.fail(f"Payload failed JSON serialization: {exc}")

    def test_real_hybrid_engine_integration(self):
        """Integration test with the live DomainAwareHybridEngine if artifacts are available."""
        if not self.has_real_artifacts or self.real_engine is None:
            self.skipTest("Live model artifacts not found; skipping integration test")

        # 1. Test authentic documentation URL (false-positive mitigation)
        res_doc = analyze_url(self.real_engine, "https://docs.python.org/3/library/urllib.html")
        self.assertEqual(res_doc["status"], "success")
        self.assertEqual(res_doc["final_verdict"], "Legitimate")
        self.assertLess(res_doc["hybrid_prob_phishing"], 0.55)
        self.assertEqual(res_doc["domain_telemetry"]["tranco_rank"], 761)

        # 2. Test multi-tenant phishing lure (tenant isolation)
        res_phish = analyze_url(self.real_engine, "http://metmask-wallet-io.godaddysites.com")
        self.assertEqual(res_phish["status"], "success")
        self.assertEqual(res_phish["final_verdict"], "Phishing")
        self.assertTrue(res_phish["domain_telemetry"]["is_multi_tenant"])
        self.assertIsNone(res_phish["domain_telemetry"]["tranco_rank"])

        # 3. Test inspect_domain on unranked educational institution
        res_edu = inspect_domain(self.real_engine, "http://sanjivani.edu.in/")
        self.assertEqual(res_edu["status"], "success")
        self.assertEqual(res_edu["registered_domain"], "sanjivani.edu.in")
        self.assertIsNone(res_edu["tranco_rank"])
        self.assertFalse(res_edu["is_multi_tenant"])

        # 4. Test example.com Tranco popularity rank #171 and anti-evasion audit
        res_ex_dom = inspect_domain(self.real_engine, "https://example.com")
        self.assertEqual(res_ex_dom["status"], "success")
        self.assertEqual(res_ex_dom["registered_domain"], "example.com")
        self.assertEqual(res_ex_dom["tranco_rank"], 171)
        self.assertIn("not proof or guarantee of safety", res_ex_dom["reputation_context"])

        # Credential lure on example.com cannot evade detection despite Tranco rank 171
        res_ex_lure = analyze_url(self.real_engine, "http://example.com/verify-account/login")
        self.assertEqual(res_ex_lure["status"], "success")
        self.assertEqual(res_ex_lure["final_verdict"], "Phishing")
        self.assertGreaterEqual(res_ex_lure["hybrid_prob_phishing"], 0.55)
        self.assertEqual(res_ex_lure["domain_telemetry"]["tranco_rank"], 171)

    def test_ranked_domain_explanation_telemetry_not_proof_of_safety(self):
        """Verify inspect_domain describes Tranco rank as popularity telemetry, not proof of safety."""
        mock_engine = MagicMock()
        mock_engine.parse_url_host.return_value = {
            "raw_host": "example.com",
            "canonical_host": "example.com",
            "registered_domain": "example.com",
            "scheme": "https",
            "path": "/",
            "query": "",
            "is_ip": False,
            "is_multi_tenant": False,
            "is_shared_platform": False,
            "is_verified_host": False,
            "tranco_rank": 171,
            "reputation_applicable": True,
        }

        result = inspect_domain(mock_engine, "https://example.com")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["tranco_rank"], 171)
        self.assertIn("ranked #171 in the Tranco Top-100k popularity list", result["reputation_context"])
        self.assertIn("not proof or guarantee of safety", result["reputation_context"])
        self.assertTrue(result["is_reserved_example_domain"])
        self.assertIn("RFC 2606", result["reputation_context"])

    def test_log_odds_adjustment_sign_consistency(self):
        """Verify analyze_url reports signed log_odds_adjustment matching adjustment_reasons and z_adj = z_raw - delta_z."""
        mock_engine = MagicMock()
        mock_engine.explain_sample.return_value = {
            "url": "https://docs.python.org/3/library/urllib.html",
            "final_prediction": "Legitimate",
            "hybrid_prob_phishing": 0.5317,
            "hybrid_prob_legitimate": 0.4683,
            "raw_model4_prob_phishing": 0.6632,
            "raw_model4_prediction": "Phishing",
            "decision_threshold": 0.55,
            "reputation_telemetry": {
                "host_info": {
                    "registered_domain": "python.org",
                    "canonical_host": "docs.python.org",
                    "tranco_rank": 761,
                    "is_multi_tenant": False,
                    "is_shared_platform": False,
                    "is_verified_host": False,
                    "is_ip": False,
                    "reputation_applicable": True,
                },
                "raw_log_odds": 0.6777,
                "delta_z": 0.5508,
                "adjustment_reasons": ["tranco_rank_761_discount(-0.5508)"],
            },
            "top_phishing_subwords": [("url", 0.0454)],
            "top_legitimate_subwords": [("python", -0.1200)],
        }

        result = analyze_url(mock_engine, "https://docs.python.org/3/library/urllib.html")
        dt = result["domain_telemetry"]
        self.assertAlmostEqual(dt["log_odds_adjustment"], -0.5508)
        self.assertAlmostEqual(dt["log_odds_discount_magnitude"], 0.5508)
        self.assertAlmostEqual(dt["raw_log_odds"], 0.6777)
        self.assertAlmostEqual(dt["adjusted_log_odds"], round(0.6777 - 0.5508, 4))
        self.assertFalse(dt["is_reserved_example_domain"])
        self.assertIn("-0.5508", dt["adjustment_reasons"][0])

    def test_reserved_example_subdomain_detection(self):
        """Verify synthetic test URLs on reserved RFC 2606 example subdomains are flagged safely."""
        if not self.has_real_artifacts or self.real_engine is None:
            self.skipTest("Live model artifacts not found; skipping integration test")

        for u in (
            "http://paypal-login.example.com/verify-account",
            "http://secure-bank-login.example.com/account/verify",
        ):
            res_dom = inspect_domain(self.real_engine, u)
            self.assertEqual(res_dom["status"], "success")
            self.assertTrue(res_dom["is_reserved_example_domain"])
            self.assertIn("RFC 2606", res_dom["reputation_context"])
            self.assertIn("synthetic URLs", res_dom["reputation_context"])

            res_ana = analyze_url(self.real_engine, u)
            self.assertEqual(res_ana["status"], "success")
            self.assertEqual(res_ana["final_verdict"], "Phishing")
            self.assertTrue(res_ana["domain_telemetry"]["is_reserved_example_domain"])
            self.assertLess(res_ana["domain_telemetry"]["log_odds_adjustment"], 0.0)
            self.assertGreater(res_ana["domain_telemetry"]["log_odds_discount_magnitude"], 0.0)


if __name__ == "__main__":
    unittest.main()
