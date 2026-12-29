"""
PhishGuard AI Security Analyst - Agent Tools
--------------------------------------------
Pure-Python, zero-network security analysis tools designed for integration with
the Gemini AI Security Analyst Agent.

Design Principles:
1. Pure Local Static Analysis: Submitted URLs are NEVER visited, resolved, or fetched.
2. Grounded Truth: Reuses the existing DomainAwareHybridEngine instance without altering
   probabilities, recalculating weights, or maintaining hidden state.
3. Strict JSON Serialization: All returned values are primitives (dict, list, str, int, float, bool, None).
4. Robust Input Validation: Handles malformed schemes, empty hosts, and non-string inputs gracefully.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit


RESERVED_RFC2606_DOMAINS = ("example.com", "example.org", "example.net")


def _is_reserved_example_domain(registered_domain: Any, canonical_host: Any) -> bool:
    """Return True if the host/domain is reserved for documentation or testing (RFC 2606)."""
    reg = str(registered_domain or "").lower().strip(".")
    host = str(canonical_host or "").lower().strip(".")
    if reg in RESERVED_RFC2606_DOMAINS:
        return True
    if host in ("example", "test", "invalid", "localhost") or host.endswith(
        (".example", ".test", ".invalid", ".localhost")
    ):
        return True
    return False


def validate_url(url: Any) -> Tuple[bool, str, str]:
    """Validate that the input is a well-formed HTTP/HTTPS URL with an explicit hostname.

    Args:
        url: The input URL candidate.

    Returns:
        Tuple[bool, str, str]: (is_valid, error_message, cleaned_url)
    """
    if not isinstance(url, str):
        return False, f"URL must be a string, got {type(url).__name__}", ""

    cleaned = url.strip()
    if not cleaned:
        return False, "URL cannot be empty or whitespace", ""

    # Parse structural URL elements
    try:
        parsed = urlsplit(cleaned)
    except Exception as exc:
        return False, f"Malformed URL syntax: {exc}", cleaned

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (
            False,
            f"Invalid URL scheme '{scheme or 'none'}'. URL must begin with http:// or https://",
            cleaned,
        )

    hostname = (parsed.hostname or "").strip(" .")
    if not hostname:
        return False, "URL does not contain a valid hostname or network address", cleaned

    return True, "", cleaned


def analyze_url(engine: Any, url: str) -> Dict[str, Any]:
    """Analyze a web URL using the existing PhishGuard hybrid detection engine.

    Grounded Tool for AI Agents:
    - Calls engine.explain_sample(url) on the existing verified engine.
    - Extracts model probabilities, final classification, Tranco ranking telemetry,
      multi-tenant boundary status, and top character-pattern attributions.
    - Does NOT contact the remote host or recalculate model probabilities.

    Args:
        engine: An initialized DomainAwareHybridEngine instance.
        url: The complete HTTP/HTTPS web address to analyze.

    Returns:
        Dict[str, Any]: A JSON-serializable dictionary with analysis results or error details.
    """
    is_valid, error_msg, cleaned_url = validate_url(url)
    if not is_valid:
        return {
            "status": "error",
            "error_type": "invalid_url",
            "message": error_msg,
            "url": str(url) if url is not None else "",
        }

    if engine is None or not hasattr(engine, "explain_sample"):
        return {
            "status": "error",
            "error_type": "invalid_engine",
            "message": "Valid PhishGuard prediction engine instance is required",
            "url": cleaned_url,
        }

    try:
        # Call the existing hybrid engine without modifying state
        raw_explanation = engine.explain_sample(cleaned_url)
    except Exception as exc:
        return {
            "status": "error",
            "error_type": "engine_exception",
            "message": f"Engine failed to analyze URL: {exc}",
            "url": cleaned_url,
        }

    # Extract domain telemetry safely
    rep_telemetry = raw_explanation.get("reputation_telemetry", {})
    host_info = rep_telemetry.get("host_info", {})

    # Format subword token lists into serializable dictionaries
    top_phishing_tokens = []
    for item in raw_explanation.get("top_phishing_subwords", []):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            top_phishing_tokens.append({
                "subword": str(item[0]),
                "weight_contribution": float(item[1]),
            })

    top_legitimate_tokens = []
    for item in raw_explanation.get("top_legitimate_subwords", []):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            top_legitimate_tokens.append({
                "subword": str(item[0]),
                "weight_contribution": float(item[1]),
            })

    # Determine RFC 2606 reserved example/documentation domain status
    is_reserved_example = _is_reserved_example_domain(
        host_info.get("registered_domain"),
        host_info.get("canonical_host"),
    )

    # Align log-odds adjustment sign with adjustment_reasons and z_adj = z_raw - delta_z
    raw_delta_z = float(rep_telemetry.get("delta_z", 0.0))
    signed_log_odds_adjustment = -raw_delta_z if raw_delta_z != 0.0 else 0.0
    raw_log_odds = rep_telemetry.get("raw_log_odds")
    adjusted_log_odds = (
        round(float(raw_log_odds) - raw_delta_z, 4)
        if raw_log_odds is not None
        else None
    )

    # Assemble structured, serializable output
    return {
        "status": "success",
        "url": cleaned_url,
        "final_verdict": str(raw_explanation.get("final_prediction", "Unknown")),
        "hybrid_prob_phishing": float(raw_explanation.get("hybrid_prob_phishing", 0.0)),
        "hybrid_prob_legitimate": float(raw_explanation.get("hybrid_prob_legitimate", 0.0)),
        "decision_threshold": float(raw_explanation.get("decision_threshold", 0.55)),
        "raw_model_prob_phishing": float(raw_explanation.get("raw_model4_prob_phishing", 0.0)),
        "raw_model_verdict": str(raw_explanation.get("raw_model4_prediction", "Unknown")),
        "domain_telemetry": {
            "registered_domain": host_info.get("registered_domain"),
            "canonical_host": host_info.get("canonical_host"),
            "tranco_rank": host_info.get("tranco_rank"),
            "is_multi_tenant": bool(host_info.get("is_multi_tenant", False)),
            "is_shared_platform": bool(host_info.get("is_shared_platform", False)),
            "is_verified_host": bool(host_info.get("is_verified_host", False)),
            "is_ip": bool(host_info.get("is_ip", False)),
            "is_reserved_example_domain": is_reserved_example,
            "reputation_applicable": bool(host_info.get("reputation_applicable", False)),
            "raw_log_odds": float(raw_log_odds) if raw_log_odds is not None else None,
            "adjusted_log_odds": adjusted_log_odds,
            "log_odds_adjustment": signed_log_odds_adjustment,
            "log_odds_discount_magnitude": raw_delta_z,
            "log_odds_formula": "z_adj = z_raw - delta_z (negative log_odds_adjustment reduces phishing risk)",
            "adjustment_reasons": list(rep_telemetry.get("adjustment_reasons", [])),
        },
        "top_phishing_subwords": top_phishing_tokens,
        "top_legitimate_subwords": top_legitimate_tokens,
    }


def inspect_domain(engine: Any, url: str) -> Dict[str, Any]:
    """Inspect domain boundary, Public Suffix List tenancy, and Tranco reputation.

    Grounded Tool for AI Agents:
    - Calls engine.parse_url_host(url) on the existing verified engine.
    - Determines if the hostname is a multi-tenant cloud service (e.g. pages.dev, godaddysites.com),
      an open redirector, an IP literal, or a verified institutional host.
    - Explicitly clarifies that unranked domains are common and not inherently malicious.

    Args:
        engine: An initialized DomainAwareHybridEngine instance.
        url: The complete HTTP/HTTPS web address to inspect.

    Returns:
        Dict[str, Any]: A JSON-serializable dictionary with domain telemetry or error details.
    """
    is_valid, error_msg, cleaned_url = validate_url(url)
    if not is_valid:
        return {
            "status": "error",
            "error_type": "invalid_url",
            "message": error_msg,
            "url": str(url) if url is not None else "",
        }

    if engine is None or not hasattr(engine, "parse_url_host"):
        return {
            "status": "error",
            "error_type": "invalid_engine",
            "message": "Valid PhishGuard prediction engine instance is required",
            "url": cleaned_url,
        }

    try:
        host_data = engine.parse_url_host(cleaned_url)
    except Exception as exc:
        return {
            "status": "error",
            "error_type": "engine_exception",
            "message": f"Engine failed to parse domain host: {exc}",
            "url": cleaned_url,
        }

    tranco_rank = host_data.get("tranco_rank")
    is_multi_tenant = bool(host_data.get("is_multi_tenant", False))
    is_shared = bool(host_data.get("is_shared_platform", False))
    is_ip = bool(host_data.get("is_ip", False))
    is_verified = bool(host_data.get("is_verified_host", False))
    reputation_applicable = bool(host_data.get("reputation_applicable", False))
    is_reserved_example = _is_reserved_example_domain(
        host_data.get("registered_domain"),
        host_data.get("canonical_host"),
    )

    # Contextual note explaining reputation eligibility without bias against unranked sites
    if is_multi_tenant:
        reputation_context = (
            "Multi-tenant hosting or site-builder platform detected. Customer subdomains "
            "are isolated at the tenant boundary and do not inherit platform popularity."
        )
    elif is_shared:
        reputation_context = (
            "Shared redirector, public file storage, or dynamic gateway. Reputation discount "
            "is strictly disabled to prevent abuse."
        )
    elif is_ip:
        reputation_context = "Raw IP address literal detected. Domain reputation does not apply."
    elif is_verified:
        reputation_context = "Verified authentic academic or institutional host outside global Tranco Top-100k."
    elif reputation_applicable:
        reputation_context = (
            f"Domain is ranked #{tranco_rank:,} in the Tranco Top-100k popularity list. "
            "Tranco rank reflects global DNS traffic popularity/prevalence, not proof or guarantee of safety."
        )
    else:
        reputation_context = (
            "Domain is not ranked in the Tranco Top-100k research list. This is normal for "
            "regional, educational, personal, or emerging legitimate websites; lack of rank "
            "does not imply malicious intent."
        )

    if is_reserved_example:
        reputation_context += (
            " Note: This domain is reserved under RFC 2606 for documentation and testing; "
            "synthetic URLs on this domain should be treated as test examples rather than real active phishing websites."
        )

    return {
        "status": "success",
        "url": cleaned_url,
        "raw_host": str(host_data.get("raw_host", "")),
        "canonical_host": str(host_data.get("canonical_host", "")),
        "registered_domain": str(host_data.get("registered_domain", "")),
        "scheme": str(host_data.get("scheme", "")),
        "path": str(host_data.get("path", "")),
        "query": str(host_data.get("query", "")),
        "is_ip": is_ip,
        "is_multi_tenant": is_multi_tenant,
        "is_shared_platform": is_shared,
        "is_verified_host": is_verified,
        "is_reserved_example_domain": is_reserved_example,
        "tranco_rank": int(tranco_rank) if tranco_rank is not None else None,
        "reputation_applicable": reputation_applicable,
        "reputation_context": reputation_context,
    }
