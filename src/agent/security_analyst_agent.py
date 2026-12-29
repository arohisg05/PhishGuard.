"""
PhishGuard AI Security Analyst Agent Controller
-----------------------------------------------
Orchestrates the conversation loop between the user, the Gemini REST API,
and PhishGuard's grounded pure-Python detection tools (analyze_url and inspect_domain).

Guarantees:
- Reuses the existing DomainAwareHybridEngine instance.
- Strictly allowlists tool execution (analyze_url and inspect_domain only).
- Enforces an execution round limit to prevent runaway loops.
- Rejects prompt injections and never executes arbitrary code.
- Local Python tools operate offline (never visit or fetch URLs); the agent sends
  the user prompt and tool evidence to Google's Gemini API when invoked.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

try:
    from .agent_prompts import SYSTEM_INSTRUCTION
    from .agent_tools import analyze_url, inspect_domain
    from .gemini_client import (
        DEFAULT_GEMINI_MODEL,
        DEFAULT_TOOL_DECLARATIONS,
        GeminiRESTClient,
        GeminiRESTError,
    )
except (ImportError, ValueError):
    from src.agent.agent_prompts import SYSTEM_INSTRUCTION
    from src.agent.agent_tools import analyze_url, inspect_domain
    from src.agent.gemini_client import (
        DEFAULT_GEMINI_MODEL,
        DEFAULT_TOOL_DECLARATIONS,
        GeminiRESTClient,
        GeminiRESTError,
    )

ALLOWED_TOOLS = {
    "analyze_url": analyze_url,
    "inspect_domain": inspect_domain,
}


class PhishGuardSecurityAnalystAgent:
    """Conversational AI Security Analyst Agent powered by Gemini and PhishGuard tools."""

    def __init__(
        self,
        engine: Any,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[GeminiRESTClient] = None,
        max_turns: int = 5,
    ):
        """Initialize the security analyst agent.

        Args:
            engine: The existing DomainAwareHybridEngine instance (reused directly).
            api_key: Optional Gemini API key. Defaults to GEMINI_API_KEY env var.
            model: Optional Gemini model name (default: gemini-3.8-flash or GEMINI_MODEL env).
            client: Optional pre-configured GeminiRESTClient (injectable for testing).
            max_turns: Maximum tool-execution rounds per query (default: 5).
        """
        if engine is None:
            raise ValueError("PhishGuardSecurityAnalystAgent requires an initialized detection engine.")

        self.engine = engine
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.max_turns = int(max_turns)

        # Use injected client if provided, else construct one
        if client is not None:
            self.client = client
        else:
            self.client = GeminiRESTClient(
                api_key=self.api_key,
                model=self.model,
            )

    def analyze(self, user_message: str) -> Dict[str, Any]:
        """Analyze a user query or URL request via Gemini function calling.

        Args:
            user_message: The user's input prompt or URL security query.

        Returns:
            Dict[str, Any]: A structured response containing:
                - status: 'success' or 'error'
                - answer: Final synthesized advice or error message
                - tool_trace: List of executed tools, arguments, and returned telemetry
                - model: The Gemini model used
        """
        user_text = (user_message or "").strip()
        if not user_text:
            return {
                "status": "error",
                "error_type": "empty_input",
                "message": "User query cannot be empty.",
                "answer": "Please provide a URL or cybersecurity question to analyze.",
                "tool_trace": [],
                "model": self.model,
            }

        # Initialize conversation contents with the user's initial message
        contents: List[Dict[str, Any]] = [
            {
                "role": "user",
                "parts": [{"text": user_text}],
            }
        ]

        tool_trace: List[Dict[str, Any]] = []
        turns = 0

        tool_config = {
            "functionCallingConfig": {
                "mode": "AUTO",
            }
        }

        while turns < self.max_turns:
            turns += 1

            # Request generation from Gemini
            try:
                response = self.client.generate_content(
                    contents=contents,
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[{"functionDeclarations": DEFAULT_TOOL_DECLARATIONS}],
                    tool_config=tool_config,
                )
            except ValueError as val_err:
                return {
                    "status": "error",
                    "error_type": "missing_api_key",
                    "message": str(val_err),
                    "answer": "Authentication Error: Gemini API key is missing. Please configure your key.",
                    "tool_trace": tool_trace,
                    "model": self.model,
                }
            except GeminiRESTError as rest_err:
                return {
                    "status": "error",
                    "error_type": "api_error",
                    "status_code": getattr(rest_err, "status_code", None),
                    "message": str(rest_err),
                    "answer": f"AI Analyst unavailable: {rest_err}",
                    "tool_trace": tool_trace,
                    "model": self.model,
                }
            except Exception as exc:
                return {
                    "status": "error",
                    "error_type": "unexpected_error",
                    "message": f"Unexpected error during analysis: {exc}",
                    "answer": "An unexpected error occurred while communicating with the AI analyst.",
                    "tool_trace": tool_trace,
                    "model": self.model,
                }

            # Extract model candidate content
            candidate = response.get("candidates", [])[0]
            model_content = candidate.get("content", {})
            parts = model_content.get("parts", [])

            # Check for functionCall parts
            function_calls = [p.get("functionCall") for p in parts if "functionCall" in p]

            if not function_calls:
                # Terminal turn: Gemini produced a final text explanation
                text_segments = [p.get("text", "") for p in parts if "text" in p]
                final_answer = "".join(text_segments).strip()
                if not final_answer:
                    final_answer = "Analysis completed. Please review the recorded tool telemetry."

                return {
                    "status": "success",
                    "answer": final_answer,
                    "tool_trace": tool_trace,
                    "model": self.model,
                }

            # Preserve model turn in conversation history before responding with tool output
            contents.append(model_content)

            # Execute requested tools locally
            function_response_parts: List[Dict[str, Any]] = []

            for fc in function_calls:
                fn_name = (fc.get("name") or "").strip()
                fn_args = fc.get("args") or {}

                # Strict allowlist verification
                if fn_name not in ALLOWED_TOOLS:
                    err_res = {
                        "status": "error",
                        "error_type": "unknown_tool",
                        "message": f"Tool '{fn_name}' is not permitted. Only 'analyze_url' and 'inspect_domain' are allowed.",
                    }
                    tool_trace.append({
                        "tool": fn_name,
                        "arguments": fn_args,
                        "status": "error",
                        "result": err_res,
                    })
                    function_response_parts.append({
                        "functionResponse": {
                            "name": fn_name,
                            "response": err_res,
                        }
                    })
                    continue

                # Argument validation
                target_url = fn_args.get("url")
                if not isinstance(target_url, str):
                    err_res = {
                        "status": "error",
                        "error_type": "invalid_argument",
                        "message": "Required string parameter 'url' was missing or invalid.",
                    }
                    tool_trace.append({
                        "tool": fn_name,
                        "arguments": fn_args,
                        "status": "error",
                        "result": err_res,
                    })
                    function_response_parts.append({
                        "functionResponse": {
                            "name": fn_name,
                            "response": err_res,
                        }
                    })
                    continue

                # Execute matching tool locally on the verified engine
                try:
                    tool_func = ALLOWED_TOOLS[fn_name]
                    tool_result = tool_func(self.engine, target_url)
                    exec_status = tool_result.get("status", "success")
                except Exception as exc:
                    tool_result = {
                        "status": "error",
                        "error_type": "tool_execution_failure",
                        "message": f"Tool execution failed: {exc}",
                        "url": target_url,
                    }
                    exec_status = "error"

                # Record in trace
                tool_trace.append({
                    "tool": fn_name,
                    "arguments": fn_args,
                    "status": exec_status,
                    "result": tool_result,
                })

                # Append functionResponse part for Gemini
                function_response_parts.append({
                    "functionResponse": {
                        "name": fn_name,
                        "response": tool_result,
                    }
                })

            # Append the user turn carrying the function responses back into the conversation
            contents.append({
                "role": "user",
                "parts": function_response_parts,
            })

        # Exceeded maximum execution loop
        return {
            "status": "error",
            "error_type": "max_turns_exceeded",
            "message": f"Maximum tool rounds ({self.max_turns}) exceeded without terminal response.",
            "answer": "Analysis reached the maximum permitted tool rounds. Please review the recorded telemetry trace.",
            "tool_trace": tool_trace,
            "model": self.model,
        }
