"""
PhishGuard AI Security Analyst Agent Package
---------------------------------------------
Tools and orchestration interfaces for AI-driven phishing analysis,
threat explanation, and security telemetry synthesis.
"""

# Corrected relative import: PhishGuardEngine is in the parent 'src' package
try:
    from ..phishguard_engine import PhishGuardEngine
except (ImportError, ValueError):
    try:
        from src.phishguard_engine import PhishGuardEngine
    except ImportError:
        PhishGuardEngine = None

# Intra-package agent tools, client, and agent exports
try:
    from .agent_tools import analyze_url, inspect_domain
    from .gemini_client import GeminiRESTClient, GeminiRESTError
    from .security_analyst_agent import PhishGuardSecurityAnalystAgent
except (ImportError, ValueError):
    from src.agent.agent_tools import analyze_url, inspect_domain
    from src.agent.gemini_client import GeminiRESTClient, GeminiRESTError
    from src.agent.security_analyst_agent import PhishGuardSecurityAnalystAgent

__all__ = [
    "analyze_url",
    "inspect_domain",
    "GeminiRESTClient",
    "GeminiRESTError",
    "PhishGuardSecurityAnalystAgent",
]

if PhishGuardEngine is not None:
    __all__.append("PhishGuardEngine")
