"""
PhishGuard - Phishing URL Detection Web Application
---------------------------------------------------
A clean, unified Streamlit interface powered by the Domain-Aware Hybrid Engine:
- Lexical ML Model: L2-regularized Logistic Regression trained with Mini-Batch SGD
  on character 3-to-5-gram subword TF-IDF representations (models/experimental/model_char_ngram.json).
- Domain Reputation Layer: Deterministic, Public Suffix List (PSL)-aware Tranco Top-100k
  popularity telemetry with tenant-boundary isolation and anti-evasion protections.
- AI Security Analyst: Gemini-powered conversational security assistant grounded in
  PhishGuard's local ML engine and domain reputation telemetry.

Privacy & Safety:
- Local ML and reputation analysis are performed offline.
- When the AI Security Analyst is used, the submitted URL and relevant analysis evidence
  are sent to Google's Gemini API for AI-generated explanations, so the AI-assisted
  workflow is not entirely offline.
- The target website is never visited or contacted over the network.
- Zero runtime dependencies on NumPy, pandas, or scikit-learn.
"""

from __future__ import annotations

import html
import json
import os
import sys

# Ensure src/ is importable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    import streamlit as st
except ImportError:
    print(
        "ERROR: Streamlit is not installed in the current Python environment.\n"
        "To run this app, install streamlit:\n"
        "    python -m pip install streamlit\n"
        "Then launch the app with:\n"
        "    python -m streamlit run app.py\n"
    )
    sys.exit(1)

from src.agent import PhishGuardSecurityAnalystAgent
from src.char_ngram_engine import CharNgramEngine
from src.domain_aware_hybrid_engine import DomainAwareHybridEngine
from src.phishguard_engine import PhishGuardEngine
from src.url_feature_extractor import extract_url_features


def _resolve_existing_path(*relative_candidates: str) -> str:
    """Resolve the first existing file path among relative candidates."""
    for rel in relative_candidates:
        full_path = os.path.join(BASE_DIR, rel)
        if os.path.isfile(full_path):
            return full_path
    return os.path.join(BASE_DIR, relative_candidates[0])


# Page configuration
st.set_page_config(
    page_title="PhishGuard - Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# PROFESSIONAL CYBERSECURITY THEME OVERRIDES (Dark Charcoal / Navy)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Dark Cybersecurity Root Backgrounds */
    html, body, [data-testid="stApp"], .stApp {
        background-color: #090d16 !important;
        color: #f1f5f9 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #090d16 !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(9, 13, 22, 0.95) !important;
        border-bottom: 1px solid #1e293b !important;
    }

    /* Container Spacing & Layout Density */
    .block-container {
        padding-top: 4.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1080px !important;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 4.25rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    div[data-testid="stVerticalBlock"] {
        gap: 0.75rem !important;
    }

    /* Professional Product Header */
    .product-header-container {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 0.95rem 1.25rem;
        margin-top: 0.25rem;
        margin-bottom: 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .product-brand-group {
        display: flex;
        flex-direction: column;
    }
    .product-title-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .product-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: 0.02em;
        margin: 0;
    }
    .product-tag {
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 2px 6px;
        border-radius: 3px;
        background-color: #1e3a8a;
        color: #93c5fd;
        border: 1px solid #2563eb;
    }
    .product-subtitle {
        color: #94a3b8;
        font-size: 0.82rem;
        margin-top: 0.15rem;
        margin-bottom: 0;
    }
    .status-strip {
        display: flex;
        gap: 0.4rem;
        flex-wrap: wrap;
    }
    .status-item {
        font-size: 0.72rem;
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
        padding: 0.15rem 0.5rem;
        border-radius: 3px;
        background-color: #111827;
        border: 1px solid #1e293b;
        color: #94a3b8;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }
    .dot-online {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: #10b981;
        display: inline-block;
    }
    .dot-telemetry {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: #38bdf8;
        display: inline-block;
    }

    /* Input Fields */
    div[data-testid="stTextInput"] input {
        background-color: #0f172a !important;
        border: 1px solid #334155 !important;
        color: #f8fafc !important;
        border-radius: 4px !important;
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 0.75rem !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 1px #3b82f6 !important;
    }

    /* Restrained Blue Buttons (Strictly NO RED) */
    button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {
        background-color: #2563eb !important;
        border: 1px solid #1d4ed8 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 4px !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1rem !important;
        transition: background-color 0.15s ease;
    }
    button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1d4ed8 !important;
        border-color: #1e40af !important;
        color: #ffffff !important;
    }
    button[kind="secondary"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #cbd5e1 !important;
        border-radius: 4px !important;
        font-size: 0.8rem !important;
        padding: 0.4rem 0.75rem !important;
    }
    button[kind="secondary"]:hover {
        background-color: #334155 !important;
        border-color: #475569 !important;
        color: #ffffff !important;
    }

    /* Metric Panels */
    div[data-testid="stMetric"] {
        background-color: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 4px !important;
        padding: 0.65rem 0.85rem !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        margin: 0 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #f8fafc !important;
        font-family: ui-monospace, SFMono-Regular, Consolas, monospace !important;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        margin-top: 0.2rem !important;
    }

    /* Verdict Indicator Cards */
    .verdict-box-legit {
        background-color: rgba(6, 78, 59, 0.25);
        border: 1px solid #059669;
        border-left: 4px solid #10b981;
        border-radius: 4px;
        padding: 0.8rem 1.15rem;
        color: #34d399;
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .verdict-box-phish {
        background-color: rgba(127, 29, 29, 0.25);
        border: 1px solid #dc2626;
        border-left: 4px solid #ef4444;
        border-radius: 4px;
        padding: 0.8rem 1.15rem;
        color: #f87171;
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }

    /* Collapsible Technical Details */
    div[data-testid="stExpander"] {
        background-color: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 4px !important;
        margin-bottom: 0.5rem !important;
    }
    details summary {
        color: #cbd5e1 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        padding: 0.5rem 0.75rem !important;
    }

    /* Distinct Chat Message Cards */
    div[data-testid="stChatMessage"] {
        background-color: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 6px !important;
        padding: 0.85rem 1.15rem !important;
        margin-bottom: 0.75rem !important;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-left: 4px solid #64748b !important;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #0b1120 !important;
        border: 1px solid #1e3a8a !important;
        border-left: 4px solid #3b82f6 !important;
    }

    /* Service Notice & Retry Banner */
    .service-notice-banner {
        background-color: rgba(69, 26, 3, 0.35);
        border: 1px solid #92400e;
        border-left: 4px solid #f59e0b;
        border-radius: 4px;
        padding: 0.85rem 1.15rem;
        color: #fde68a;
        font-size: 0.88rem;
        line-height: 1.5;
        margin-bottom: 0.75rem;
    }
    .service-notice-banner code {
        color: #fde68a !important;
        background-color: #1f1406 !important;
        padding: 2px 5px !important;
        border-radius: 3px !important;
    }

    /* Section Subheadings */
    .section-title {
        color: #f1f5f9;
        font-size: 0.95rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        margin-top: 0.75rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 1. MODEL LOADERS (Cached in memory)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_hybrid_engine() -> DomainAwareHybridEngine:
    """Load the primary Domain-Aware Hybrid Engine.
    
    Combines character n-gram subword logistic regression with deterministic
    Tranco Top-100k domain reputation and PSL tenant-boundary isolation.
    """
    model_path = _resolve_existing_path(
        os.path.join("models", "experimental", "model_char_ngram.json"),
        os.path.join("models", "model_char_ngram.json"),
    )
    tranco_path = _resolve_existing_path(
        os.path.join("data", "reputation", "tranco_top100k.json"),
        os.path.join("data", "tranco_top100k.json"),
    )
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model 4 artifact missing: {model_path}")
    if not os.path.isfile(tranco_path):
        raise FileNotFoundError(f"Tranco snapshot missing: {tranco_path}")

    return DomainAwareHybridEngine(
        char_model_path=model_path,
        tranco_snapshot_path=tranco_path,
        alpha=1.3,
        threshold=0.55,
        enable_http_bare_discount=True,
    )


@st.cache_resource
def load_url_engine() -> PhishGuardEngine:
    """Backward-compatible loader for the 19-feature Random Forest model."""
    model_path = _resolve_existing_path(
        os.path.join("models", "phishguard_url_trees.json"),
        os.path.join("models", "phishguard_trees.json"),
    )
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Production URL model artifact missing: {model_path}")
    return PhishGuardEngine(model_path)


@st.cache_resource
def load_engine() -> PhishGuardEngine:
    """Backward-compatible loader for the 49-feature webpage DOM model."""
    model_path = _resolve_existing_path(
        os.path.join("models", "phishguard_trees.json"),
        os.path.join("models", "phishguard_url_trees.json"),
    )
    return PhishGuardEngine(model_path)


# Safely initialize primary detector on startup
try:
    engine = load_hybrid_engine()
except Exception as exc:
    st.error(f"Failed to initialize PhishGuard Engine: {exc}")
    st.stop()


# -----------------------------------------------------------------------------
# 2. AI SECURITY ANALYST HELPERS
# -----------------------------------------------------------------------------
def get_gemini_api_key() -> str | None:
    """Retrieve Gemini API key from Streamlit secrets or environment variables.
    
    Priority:
    1. st.secrets["GEMINI_API_KEY"]
    2. os.environ.get("GEMINI_API_KEY")
    """
    try:
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if key:
                return key
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    return None


def get_gemini_model() -> str:
    """Retrieve configured Gemini model from secrets or environment, defaulting to gemini-3.8-flash."""
    try:
        if hasattr(st, "secrets") and "GEMINI_MODEL" in st.secrets:
            model = str(st.secrets["GEMINI_MODEL"]).strip()
            if model:
                return model
    except Exception:
        pass

    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model

    return "gemini-3.8-flash"


def get_security_agent(
    hybrid_engine: DomainAwareHybridEngine,
    api_key: str | None = None,
    model: str | None = None,
) -> PhishGuardSecurityAnalystAgent:
    """Construct a PhishGuardSecurityAnalystAgent instance reusing the existing engine."""
    resolved_key = api_key or get_gemini_api_key()
    resolved_model = model or get_gemini_model()
    return PhishGuardSecurityAnalystAgent(
        engine=hybrid_engine,
        api_key=resolved_key,
        model=resolved_model,
    )


def format_agent_query(user_query: str, current_url: str | None = None) -> str:
    """Format the query sent to the AI Security Analyst with active URL context."""
    cleaned_query = (user_query or "").strip()
    cleaned_url = (current_url or "").strip()

    if not cleaned_url:
        return cleaned_query

    # If the user's prompt already explicitly references the current URL, avoid duplicate prefix
    if cleaned_url in cleaned_query:
        return cleaned_query

    return (
        f"Context: The currently inspected URL in PhishGuard is '{cleaned_url}'.\n\n"
        f"User Inquiry: {cleaned_query}"
    )


# -----------------------------------------------------------------------------
# 3. PROFESSIONAL PRODUCT HEADER & ARCHITECTURE SPECIFICATIONS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="product-header-container">
        <div class="product-brand-group">
            <div class="product-title-row">
                <span class="product-title">🛡️ PhishGuard</span>
                <span class="product-tag">HYBRID THREAT RADAR</span>
            </div>
            <div class="product-subtitle">Deterministic Subword Classification & AI Security Analyst Console</div>
        </div>
        <div class="status-strip">
            <span class="status-item"><span class="dot-online"></span>Engine: Offline Active</span>
            <span class="status-item"><span class="dot-telemetry"></span>Tranco Top-100k</span>
            <span class="status-item">Tenant Isolation: Enforced</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("System Architecture & Privacy Specifications", expanded=False):
    st.markdown(
        """
        * **Lexical Model:** Evaluates character 3-to-5-gram subword patterns using an L2-regularized 
          Logistic Regression model trained with Mini-Batch SGD (`model_char_ngram.json`).
        * **Reputation Telemetry:** Adjusts the model's risk score using an offline **Tranco Top-100k** 
          research ranking list. *(Note: Tranco rank reflects global DNS popularity telemetry, not 
          proof of safety; popularity is a deterministic adjustment policy, not a separate ML model.)*
        * **Safety Protections:** Public Suffix List (PSL)-aware tenant isolation blocks reputation 
          discounts on user-controlled subdomains (`godaddysites.com`, `pages.dev`, `firebaseapp.com`), 
          and anti-evasion gates restrict discounts on aggressive credential-harvesting lures.
        * **Privacy Guarantee:** Local ML and reputation analysis are performed offline.
          URLs and relevant evidence are sent to Google's Gemini API when the AI Analyst is used,
          so the AI-assisted workflow is not entirely offline. PhishGuard never downloads webpage
          content, and the target website is never visited or contacted over the network.
        """
    )

# -----------------------------------------------------------------------------
# 4. PRIMARY URL SCANNER SECTION
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">🔍 URL Inspection Console</div>', unsafe_allow_html=True)

# Handle sample URL selection before widget instantiation
if "selected_sample_url" in st.session_state:
    st.session_state["phishguard_url_input"] = st.session_state.pop("selected_sample_url")

col_input, col_btn = st.columns([5, 1])
with col_input:
    user_url = st.text_input(
        "Target URL to inspect:",
        placeholder="Enter URL to analyze (e.g. https://www.google.com, https://github.com/login, http://chase-update.firebaseapp.com)",
        label_visibility="collapsed",
        key="phishguard_url_input",
    )
with col_btn:
    analyze_button = st.button("Check URL", type="primary", use_container_width=True)

# Compact Sample URL shortcuts for rapid testing
sample_c1, sample_c2, sample_c3, sample_c4 = st.columns(4)
with sample_c1:
    if st.button("Sample: Google", key="s_google", type="secondary", use_container_width=True):
        st.session_state["selected_sample_url"] = "https://www.google.com"
        st.rerun()
with sample_c2:
    if st.button("Sample: GitHub Login", key="s_gh", type="secondary", use_container_width=True):
        st.session_state["selected_sample_url"] = "https://github.com/login"
        st.rerun()
with sample_c3:
    if st.button("Sample: Phish Lure", key="s_lure", type="secondary", use_container_width=True):
        st.session_state["selected_sample_url"] = "http://example.com/verify-account/login"
        st.rerun()
with sample_c4:
    if st.button("Sample: PaaS Tenant", key="s_tenant", type="secondary", use_container_width=True):
        st.session_state["selected_sample_url"] = "http://chase-security-verify.firebaseapp.com/auth"
        st.rerun()

# Execution of URL Analysis
if analyze_button:
    stripped_url = user_url.strip() if user_url else ""
    if not stripped_url:
        st.warning("Please enter a URL before clicking 'Check URL'.")
    else:
        try:
            probs = engine.predict_proba_sample(stripped_url)
            prob_phish = float(probs[0])
            prob_legit = float(probs[1])
            pred_class = engine.predict_sample(stripped_url)
            exp_details = engine.explain_sample(stripped_url)

            # Persist in session state
            st.session_state["last_analyzed_url"] = stripped_url
            st.session_state["last_analysis"] = {
                "url": stripped_url,
                "prob_phish": prob_phish,
                "prob_legit": prob_legit,
                "pred_class": pred_class,
                "exp_details": exp_details,
            }
        except ValueError as val_err:
            st.error(f"Invalid URL Format: {val_err}")
        except Exception as exc:
            st.error(f"Analysis Error: Unexpected failure during inspection: {exc}")

# Display Analysis Results if available in session state
if "last_analysis" in st.session_state:
    analysis = st.session_state["last_analysis"]
    stripped_url = analysis["url"]
    prob_phish = analysis["prob_phish"]
    prob_legit = analysis["prob_legit"]
    pred_class = analysis["pred_class"]
    exp_details = analysis["exp_details"]
    rep_data = exp_details["reputation_telemetry"]
    host_data = rep_data["host_info"]

    # A. Crisp Verdict Banner
    if pred_class == 1:
        st.markdown(
            f'<div class="verdict-box-legit">VERDICT: LIKELY LEGITIMATE &nbsp;|&nbsp; Calibrated Risk: {prob_phish * 100:.2f}%</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="verdict-box-phish">VERDICT: LIKELY PHISHING &nbsp;|&nbsp; Calibrated Risk: {prob_phish * 100:.2f}%</div>',
            unsafe_allow_html=True,
        )

    # B. Key Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Hybrid Risk",
            f"{prob_phish * 100:.1f}%",
            help="Final calibrated probability of phishing.",
        )
    with c2:
        st.metric(
            "Threshold",
            f"{engine.threshold * 100:.1f}%",
            help="Decision boundary. Risk >= threshold is classified as Phishing.",
        )
    with c3:
        raw_p = exp_details["raw_model4_prob_phishing"]
        st.metric(
            "Lexical Score",
            f"{raw_p * 100:.1f}%",
            help="Raw probability from the character 3-to-5-gram subword model prior to reputation adjustment.",
        )
    with c4:
        tr_rank = host_data.get("tranco_rank")
        tr_display = f"#{tr_rank:,}" if tr_rank is not None else "Unranked"
        st.metric(
            "Tranco Rank",
            tr_display,
            help="Global DNS popularity ranking in the local Tranco Top-100k snapshot. Measures popularity, not safety or trustworthiness.",
        )

    # C. Visual Risk Progress Indicator
    st.progress(prob_phish)
    st.caption(
        f"Decision boundary: **{engine.threshold * 100:.1f}%** | Target: `{stripped_url}`"
    )

    # D. Contextual Policy Explanation
    reg_dom = str(host_data.get("registered_domain") or "").lower().strip(".")
    canon_host = str(host_data.get("canonical_host") or "").lower().strip(".")
    is_reserved_example = (
        reg_dom in ("example.com", "example.org", "example.net")
        or canon_host.endswith((".example", ".test", ".invalid", ".localhost"))
        or canon_host in ("example", "test", "invalid", "localhost")
    )

    if pred_class == 1 and raw_p >= engine.threshold:
        tranco_rank = host_data.get("tranco_rank")
        rank_str = (
            f"Rank #{tranco_rank:,}"
            if tranco_rank is not None
            else "Not ranked in the Tranco list"
        )
        st.info(
            f"Popularity Adjustment Applied: The raw lexical model initially estimated elevated risk ({raw_p * 100:.1f}%) "
            f"due to sensitive tokens. Local Tranco popularity telemetry for `{host_data['registered_domain']}` ({rank_str}) "
            f"lowered the score to {prob_phish * 100:.1f}% (below the {engine.threshold * 100:.1f}% threshold). "
            "Tranco rank reflects popularity, not proof of safety."
        )
    elif host_data["is_multi_tenant"]:
        st.warning(
            f"Tenant Isolation Enforced: `{host_data['registered_domain']}` is a multi-tenant hosting platform. "
            "Customer subdomains do not inherit root platform popularity, ensuring lure pages cannot evade detection."
        )
    elif host_data["is_shared_platform"]:
        st.warning(
            f"Shared Gateway Policy: `{host_data['registered_domain']}` is a shared file host or URL redirector. "
            "Reputation discounts are strictly disabled."
        )
    elif host_data["is_ip"]:
        st.warning("Raw IP Address: The URL uses a bare IP address rather than a registered domain name.")
    elif pred_class == 0:
        st.warning(
            f"Phishing Indicators Detected: Calibrated risk ({prob_phish * 100:.1f}%) meets or exceeds "
            f"the {engine.threshold * 100:.1f}% decision threshold."
        )
    else:
        st.success(
            f"Below Threshold: Calibrated risk ({prob_phish * 100:.1f}%) is below the {engine.threshold * 100:.1f}% "
            "decision threshold. This is a statistical estimate, not a guarantee of safety."
        )

    if is_reserved_example:
        st.caption(
            f"ℹ️ **Reserved Example Domain (RFC 2606):** `{reg_dom or canon_host}` is reserved for documentation "
            "and testing. Synthetic URLs on this domain should be treated as test examples rather than real, "
            "active phishing websites. Its Tranco rank reflects global DNS query volume, not trustworthiness."
        )

    # E. Technical Telemetry Details (Collapsible)
    with st.expander("Domain Reputation & Policy Details", expanded=True):
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.markdown(f"**Registered Domain:**\n`{host_data['registered_domain']}`")
            raw_host = host_data.get("raw_host") or host_data.get("canonical_host") or ""
            st.markdown(f"**Hostname / Target:**\n`{raw_host}`")
        with col_d2:
            r_val = host_data["tranco_rank"]
            r_txt = f"#{r_val:,}" if r_val is not None else "Unranked in Tranco"
            st.markdown(f"**Tranco Popularity:**\n`{r_txt}`")
            st.markdown(f"**Scheme:**\n`{host_data['scheme'].upper()}`")
        with col_d3:
            dz_discount = float(rep_data["delta_z"])
            signed_dz = -dz_discount if dz_discount != 0.0 else 0.0
            if dz_discount > 0.0:
                st.markdown(f"**Log-Odds Adjustment (z_adj − z_raw):**\n`{signed_dz:+.4f}` *(reduces risk)*")
            else:
                st.markdown("**Log-Odds Adjustment (z_adj − z_raw):**\n`0.0000` *(none)*")
            if host_data["is_multi_tenant"]:
                pol = "Multi-Tenant Isolated (0 Reputation)"
            elif host_data["is_shared_platform"]:
                pol = "Shared Gateway (0 Reputation)"
            elif host_data["is_ip"]:
                pol = "Raw IP (0 Reputation)"
            elif host_data["is_verified_host"]:
                pol = "Verified Host Policy Applied"
            elif host_data["reputation_applicable"]:
                pol = "Tranco Popularity Discount Applied"
            else:
                pol = "Standard Scoring (Unranked)"
            st.markdown(f"**Active Safety Policy:**\n`{pol}`")
        raw_z = rep_data.get("raw_log_odds")
        if raw_z is not None:
            adj_z = float(raw_z) - dz_discount
            reasons = rep_data.get("adjustment_reasons") or []
            reason_txt = ", ".join(reasons) if reasons else "none"
            st.caption(
                f"Log-odds math: `z_adj = z_raw − Δz_discount` = `{float(raw_z):+.4f} − {dz_discount:.4f}` "
                f"= `{adj_z:+.4f}` | Reasons: `{reason_txt}`"
            )

    with st.expander("Subword Token Explainability (Lexical Model)", expanded=False):
        st.markdown(
            "Character 3-to-5-gram subword weights indicating statistical association with phishing versus legitimacy:"
        )
        col_tok_phish, col_tok_legit = st.columns(2)
        with col_tok_phish:
            st.markdown("**Top Phishing Subwords (+Risk):**")
            if exp_details["top_phishing_subwords"]:
                for tok, w in exp_details["top_phishing_subwords"]:
                    st.markdown(f"- `{tok}` : `+{w:.4f}`")
            else:
                st.caption("None detected.")
        with col_tok_legit:
            st.markdown("**Top Legitimate Subwords (-Risk):**")
            if exp_details["top_legitimate_subwords"]:
                for tok, w in exp_details["top_legitimate_subwords"]:
                    st.markdown(f"- `{tok}` : `{w:.4f}`")
            else:
                st.caption("None detected.")

    with st.expander("Security Advisory & Operational Notes", expanded=False):
        st.info(
            "Security Advisory: Local ML detection and Tranco popularity checks run offline on the host. "
            "When the AI Security Analyst is used, the URL and relevant analysis evidence are sent to Google's Gemini API. "
            "Predictions are statistical estimates, not absolute guarantees of safety. "
            "The presence of HTTPS (`https://`) does not guarantee trustworthiness, and popular domains "
            "do not guarantee that hosted or user-generated content is safe. Never submit credentials on unverified pages."
        )

# -----------------------------------------------------------------------------
# 5. AI SECURITY ANALYST CONSOLE
# -----------------------------------------------------------------------------
st.markdown('<div class="section-title">🤖 AI Security Analyst Console</div>', unsafe_allow_html=True)
st.caption(
    "Grounds conversational analysis on PhishGuard's local ML engine and Tranco popularity telemetry. "
    "Local ML and reputation analysis are performed offline. "
    "URLs and relevant evidence are sent to Google's Gemini API when the AI Analyst is used "
    "(so the AI-assisted workflow is not entirely offline). "
    "The target website is never visited or contacted over the network."
)

api_key = get_gemini_api_key()
if not api_key:
    st.warning(
        "Gemini API Key Required: Configure `GEMINI_API_KEY` in `.streamlit/secrets.toml` or set the "
        "`GEMINI_API_KEY` environment variable to interact with the AI Security Analyst. "
        "The offline PhishGuard ML engine above remains fully operational."
    )

# Active URL context badge
current_url = st.session_state.get("last_analyzed_url")
if current_url:
    st.info(f"Target Under Analysis: `{current_url}`")
else:
    st.info("General Threat Intelligence Mode: No URL analyzed yet. You can ask general cybersecurity questions.")

# Initialize conversation history in session state
if "analyst_chat_history" not in st.session_state:
    st.session_state["analyst_chat_history"] = []

# Quick Inquiry Shortcuts (active when URL is analyzed and API key is present)
quick_query = None
if current_url and api_key:
    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("Explain Verdict", key="q_verdict", type="secondary", use_container_width=True):
            quick_query = f"Explain why {current_url} received its prediction and explain the probability score versus the threshold."
    with q2:
        if st.button("Inspect Domain", key="q_domain", type="secondary", use_container_width=True):
            quick_query = f"Inspect the domain reputation and hosting context for {current_url} and explain what Tranco ranking means."
    with q3:
        if st.button("Safety Precautions", key="q_precautions", type="secondary", use_container_width=True):
            quick_query = f"What practical safety precautions and verification steps should a user take regarding {current_url}?"

# Question Input Form
with st.form("analyst_query_form", clear_on_submit=True):
    col_ask, col_btn_ask = st.columns([5, 1])
    with col_ask:
        user_question = st.text_input(
            "Ask a security analyst question:",
            placeholder="e.g. Why is this URL flagged? What do the subwords indicate? Is this domain safe?",
            label_visibility="collapsed",
            disabled=(api_key is None),
        )
    with col_btn_ask:
        submit_button = st.form_submit_button(
            "Ask Analyst",
            type="primary",
            use_container_width=True,
            disabled=(api_key is None),
        )

# Execute user query
active_query = None
if "retry_active_query" in st.session_state:
    active_query = st.session_state.pop("retry_active_query")
elif submit_button and user_question and user_question.strip():
    active_query = user_question.strip()
elif quick_query:
    active_query = quick_query

if active_query:
    if not api_key:
        st.error("Cannot query the AI Security Analyst because no Gemini API key is configured.")
    else:
        st.session_state["analyst_chat_history"].append({
            "role": "user",
            "content": active_query,
        })
        formatted_prompt = format_agent_query(active_query, current_url)

        with st.spinner("PhishGuard Analyst is querying telemetry..."):
            try:
                agent = get_security_agent(engine, api_key=api_key)
                result = agent.analyze(formatted_prompt)

                st.session_state["analyst_chat_history"].append({
                    "role": "assistant",
                    "content": result.get("answer", "No response returned."),
                    "tool_trace": result.get("tool_trace", []),
                    "status": result.get("status", "success"),
                    "status_code": result.get("status_code"),
                    "error_type": result.get("error_type"),
                    "model": result.get("model", get_gemini_model()),
                    "retry_query": active_query,
                })
            except Exception as exc:
                st.session_state["analyst_chat_history"].append({
                    "role": "assistant",
                    "content": f"An error occurred while consulting the AI Security Analyst: {exc}",
                    "tool_trace": [],
                    "status": "error",
                    "status_code": None,
                    "error_type": "unexpected_error",
                    "model": get_gemini_model(),
                    "retry_query": active_query,
                })

# Render Conversation History
history = st.session_state["analyst_chat_history"]
if history:
    col_hist_title, col_new_chat = st.columns([5, 1])
    with col_hist_title:
        st.markdown("<div style='font-size:0.8rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; padding-top:0.4rem;'>Analyst Briefing History</div>", unsafe_allow_html=True)
    with col_new_chat:
        if st.button("New conversation", key="btn_reset_chat", type="secondary", use_container_width=True):
            st.session_state["analyst_chat_history"] = []
            st.rerun()

    def render_chat_entry(msg: dict, msg_idx: int = 0):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(f"**Operator Query:**\n\n{msg['content']}")
        else:
            with st.chat_message("assistant"):
                if msg.get("status") == "error":
                    content_text = str(msg.get("content", ""))
                    safe_content_html = html.escape(content_text)
                    status_code = msg.get("status_code")
                    is_503 = (
                        status_code == 503
                        or (
                            status_code is None
                            and (
                                "http 503" in content_text.lower()
                                or "high demand" in content_text.lower()
                            )
                        )
                    )
                    if is_503:
                        safe_model_html = html.escape(str(msg.get("model", get_gemini_model())))
                        st.markdown(
                            f'<div class="service-notice-banner">'
                            f'<strong>⚠️ Gemini Service Temporary Notice (HTTP 503 - High Demand)</strong><br>'
                            f'Google’s Gemini API reported that model <code>{safe_model_html}</code> '
                            f'is currently experiencing high global traffic and temporary capacity spikes.<br><br>'
                            f'<em>Independent ML Protection: PhishGuard’s local hybrid ML detector and Tranco popularity '
                            f'lookup above operate offline and remain fully functional.</em>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="service-notice-banner">'
                            f'<strong>⚠️ AI Analyst Error</strong><br>'
                            f'{safe_content_html}<br><br>'
                            f'<em>Independent ML Protection: PhishGuard’s local ML hybrid engine above remains operational offline.</em>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    retry_q = msg.get("retry_query")
                    if retry_q:
                        r_col1, r_col2 = st.columns([1, 2])
                        with r_col1:
                            if st.button("🔄 Retry Consultation", key=f"btn_retry_{msg_idx}", type="primary", use_container_width=True):
                                if st.session_state["analyst_chat_history"]:
                                    st.session_state["analyst_chat_history"] = [
                                        m for m in st.session_state["analyst_chat_history"] if m != msg
                                    ]
                                st.session_state["retry_active_query"] = retry_q
                                st.rerun()
                else:
                    st.markdown(f"**PhishGuard Analyst Assessment:**\n\n{msg['content']}")
                    tool_trace = msg.get("tool_trace", [])
                    with st.expander("Agent Tool Execution Trace", expanded=False):
                        if tool_trace:
                            for idx, step in enumerate(tool_trace, 1):
                                st.markdown(f"**Step {idx}: Executed Tool `{step.get('tool')}`**")
                                st.markdown(f"- Status: `{step.get('status')}`")
                                st.markdown("- Parameters:")
                                st.json(step.get("arguments", {}))
                                st.markdown("- Structured Result:")
                                st.json(step.get("result", {}))
                                if idx < len(tool_trace):
                                    st.divider()
                        else:
                            st.caption("Agent resolved inquiry using foundational threat intelligence; no local engine tool calls required.")

    # Show older messages in an expander if history exceeds 2 messages (1 exchange)
    if len(history) > 2:
        older = history[:-2]
        recent = history[-2:]
        with st.expander(f"Previous messages ({len(older)})", expanded=False):
            for i, m in enumerate(older):
                render_chat_entry(m, msg_idx=i)
        for j, m in enumerate(recent, len(older)):
            render_chat_entry(m, msg_idx=j)
    else:
        for k, m in enumerate(history):
            render_chat_entry(m, msg_idx=k)
