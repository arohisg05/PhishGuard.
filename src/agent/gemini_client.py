"""
PhishGuard AI Security Analyst - Gemini REST Client
---------------------------------------------------
A pure-Python REST client for the Google Gemini generateContent API,
operating via the standard 'requests' library without requiring
external compiled binary SDKs (compatible with Windows Smart App Control).

Security & Privacy Guarantees:
- Uses the official 'x-goog-api-key' HTTP header for authentication.
- API keys are NEVER embedded in URL query parameters, exception strings,
  debug logs, or prompts.
- All HTTP calls are subject to configurable timeouts and defensive error handling.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional
import requests

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Allowlisted Gemini Function Declarations for PhishGuard Tools
DEFAULT_TOOL_DECLARATIONS = [
    {
        "name": "analyze_url",
        "description": (
            "Analyses a URL using the existing PhishGuard hybrid ML engine and returns its "
            "prediction, probability scores, threshold, domain reputation telemetry, and "
            "character-pattern evidence."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "url": {
                    "type": "STRING",
                    "description": "The complete HTTP or HTTPS URL to analyze.",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "inspect_domain",
        "description": (
            "Inspects the hostname, registered domain, hosting context, and reputation "
            "information using the existing PhishGuard domain parser."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "url": {
                    "type": "STRING",
                    "description": "The complete HTTP or HTTPS URL to inspect domain structure and reputation.",
                }
            },
            "required": ["url"],
        },
    },
]


class GeminiRESTError(Exception):
    """Custom exception raised for network, HTTP, or API errors without exposing credentials."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        error_details: Optional[Dict[str, Any]] = None,
    ):
        # Scrub any potential accidental API key pattern from the error message
        scrubbed = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[REDACTED_API_KEY]", str(message))
        super().__init__(scrubbed)
        self.status_code = status_code
        self.error_details = error_details or {}


class GeminiRESTClient:
    """Lightweight, resilient REST client for Google's Gemini generateContent API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
        request_func: Optional[Callable[..., Any]] = None,
    ):
        """Initialize the Gemini REST client.

        Args:
            api_key: Optional Gemini API key. Defaults to GEMINI_API_KEY environment variable.
            model: Optional model identifier. Defaults to GEMINI_MODEL env var or gemini-3.8-flash.
            timeout: Maximum request timeout in seconds (default: 30.0).
            request_func: Optional injectable HTTP request callable for testing (defaults to requests.post).
        """
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.timeout = float(timeout)
        self._request_func = request_func or requests.post

    def _sanitize_error_text(self, text: str) -> str:
        """Ensure no API key or sensitive token leaks into error strings."""
        if not text:
            return ""
        scrubbed = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[REDACTED_API_KEY]", str(text))
        if self.api_key and len(self.api_key) > 5:
            scrubbed = scrubbed.replace(self.api_key, "[REDACTED_API_KEY]")
        return scrubbed

    def generate_content(
        self,
        contents: List[Dict[str, Any]],
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send a generateContent request to the Gemini REST API.

        Args:
            contents: Conversation message list formatted according to Gemini REST schema.
            system_instruction: Optional system prompt text.
            tools: Optional tool declarations list.
            tool_config: Optional tool execution configuration (e.g. AUTO mode).

        Returns:
            Dict[str, Any]: Parsed JSON response dictionary from Gemini.

        Raises:
            ValueError: If the API key is missing.
            GeminiRESTError: If a network error, timeout, HTTP error, or malformed JSON occurs.
        """
        if not self.api_key or not str(self.api_key).strip():
            raise ValueError(
                "Gemini API key is required. Provide it via constructor or GEMINI_API_KEY environment variable."
            )

        url = GEMINI_BASE_URL.format(model=self.model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": str(self.api_key).strip(),
        }

        # Build payload according to official Gemini REST generateContent schema
        payload: Dict[str, Any] = {
            "contents": contents,
        }

        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": str(system_instruction)}]
            }

        if tools:
            payload["tools"] = tools

        if tool_config:
            payload["toolConfig"] = tool_config

        # Execute HTTP POST request safely
        try:
            response = self._request_func(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.exceptions.Timeout as exc:
            raise GeminiRESTError(
                f"Gemini API request timed out after {self.timeout} seconds."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            safe_msg = self._sanitize_error_text(str(exc))
            raise GeminiRESTError(
                f"Network connection to Gemini API failed: {safe_msg}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            safe_msg = self._sanitize_error_text(str(exc))
            raise GeminiRESTError(
                f"Failed to transmit request to Gemini API: {safe_msg}"
            ) from exc
        except Exception as exc:
            safe_msg = self._sanitize_error_text(str(exc))
            raise GeminiRESTError(f"Unexpected request error: {safe_msg}") from exc

        # Parse JSON response body
        try:
            data = response.json()
        except Exception as exc:
            status = getattr(response, "status_code", None)
            raise GeminiRESTError(
                f"Gemini API returned invalid non-JSON payload (HTTP {status}).",
                status_code=status,
            ) from exc

        # Handle Gemini API HTTP errors or error JSON envelopes
        if response.status_code != 200 or "error" in data:
            error_obj = data.get("error", {}) if isinstance(data, dict) else {}
            api_msg = error_obj.get("message", f"HTTP {response.status_code}")
            safe_msg = self._sanitize_error_text(api_msg)
            raise GeminiRESTError(
                f"Gemini API error (HTTP {response.status_code}): {safe_msg}",
                status_code=response.status_code,
                error_details=error_obj,
            )

        # Validate candidate structure
        candidates = data.get("candidates")
        if not candidates or not isinstance(candidates, list) or len(candidates) == 0:
            prompt_feedback = data.get("promptFeedback", {})
            block_reason = prompt_feedback.get("blockReason")
            if block_reason:
                raise GeminiRESTError(
                    f"Gemini API returned no candidates because the prompt was blocked ({block_reason}).",
                    status_code=response.status_code,
                    error_details=prompt_feedback,
                )
            raise GeminiRESTError(
                "Gemini API response contained no candidate outputs.",
                status_code=response.status_code,
                error_details=data,
            )

        return data
