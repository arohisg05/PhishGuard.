# PhishGuard 🛡️

**Offline Machine Learning & Domain-Aware Hybrid Phishing URL Detection**

PhishGuard is an offline phishing detection system and research framework designed to classify web URLs as **Phishing** or **Legitimate** in real time, without visiting the target website or sending network requests.

---

## 📌 Project Overview

Phishing attacks trick users into disclosing sensitive information (credentials, financial details, recovery phrases) by impersonating legitimate entities. Traditional blocklists struggle to detect zero-hour URLs, while heavy network-based crawlers introduce latency and privacy risks.

PhishGuard addresses this through **lexical pattern analysis** and **reputation-aware hybrid filtering**:
* **Class 0 → Phishing**: Malicious links, credential harvesters, or deceptive subdomains.
* **Class 1 → Legitimate**: Genuine websites, documentation portals, and authentic services.

### Key Architectural Principles
1. **Zero Runtime Dependencies**: The inference engines are implemented in **pure Python** (standard library only: `math`, `json`, `re`, `urllib.parse`). There is **zero dependency** on NumPy, pandas, or scikit-learn at runtime.
2. **Offline & Privacy-Preserving**: Classification occurs purely by inspecting the input URL string. The target website is never resolved or contacted.
3. **Sub-Millisecond Latency**: Inference executes in **0.03 to 0.06 ms per URL** (>17,000 URLs/second), making it suitable for edge firewalls, browser extensions, and mail gateways.

---

## 🌐 The Web Application (`app.py`)

The PhishGuard web interface is built with [Streamlit](https://streamlit.io/) and features two distinct options:

```
┌─────────────────────────────────────────────────────────────┐
│                    🛡️ PhishGuard ML Demo                    │
├──────────────────────────────┬──────────────────────────────┤
│      🔗 Check a URL          │ 🧪 Experimental Hybrid Preview│
│  (Production Random Forest)  │  (Model 4 + Tranco Top-100k) │
└──────────────────────────────┴──────────────────────────────┘
```

### 1. 🔗 Option 1: "Check a URL" (Production Model)
* **Model Architecture**: 100-tree Random Forest model (`models/phishguard_url_trees.json`) executed via a custom pure-Python decision tree walker ([`PhishGuardEngine`](src/phishguard_engine.py)).
* **Feature Extraction**: Extracts **19 deterministic lexical and structural URL features** ([`src/url_feature_extractor.py`](src/url_feature_extractor.py)), including:
  * URL length, hostname length, path length, and query length.
  * Dot count, hyphen count, slash count, digit count, and special character ratios.
  * Subdomain depth, Shannon character entropy, and suspicious security keyword flags.
* **Intended Use**: Stable baseline classification for general URLs.

### 2. 🧪 Option 2: "Experimental Hybrid Preview" (Research Prototype)
* **Model Architecture**: Character 3-to-5-gram TF-IDF linear classifier (Model 4, [`models/experimental/model_char_ngram.json`](models/experimental/model_char_ngram.json)) combined with deterministic, Public Suffix List (PSL)-aware domain reputation ([`DomainAwareHybridEngine`](src/domain_aware_hybrid_engine.py)).
* **Reputation Engine**: Uses a curated offline snapshot of the **Tranco Top-100k** research ranking ([`data/reputation/tranco_top100k.json`](data/reputation/tranco_top100k.json)).
* **Anti-Evasion & Tenant-Boundary Isolation**:
  * **73 Multi-Tenant Suffixes**: User-generated subdomains on site-builder and hosting platforms (`godaddysites.com`, `squarespace.com`, `wixstudio.com`, `gitbook.io`, `pages.dev`, `vercel.app`, `firebaseapp.com`, `s3.amazonaws.com`) are isolated at the tenant boundary and **never** inherit parent domain reputation.
  * **Corporate Apex Preservation**: Authentic corporate subdomains (`docs.python.org`, `accounts.google.com`, `en.wikipedia.org`, `www.squarespace.com`) correctly receive legitimate reputation credits.
  * **Safety Gate**: Restricts reputation discounts on high-confidence phishing indicators ($z_{\text{raw}} \ge 2.2$).
* **Features**: Side-by-side probability comparison, interactive threshold selector (`0.50` vs `0.55`), subword token attribution (showing top positive/negative character n-grams), and live domain telemetry.

---

## 📊 Verified Test Results & Empirical Benchmarks

All reported metrics are verified and reproducible. The project strictly separates **automated unit/integration tests**, **held-out corpus benchmarks**, and **diagnostic manual URL tests**.

### A. Automated Code-Integrity Tests (100% Passing)
The test suite validates model loading, input validation, numerical reproducibility, latency, and tenant-boundary isolation:

| Test Suite | Focus Area | Tests Executed | Result |
| :--- | :--- | :---: | :---: |
| [`tests/test_domain_aware_hybrid_engine.py`](tests/test_domain_aware_hybrid_engine.py) | PSL parsing, tenant isolation, anti-evasion, FP mitigation | 7 | **PASS** (7/7) |
| [`tests/test_experimental_preview.py`](tests/test_experimental_preview.py) | Streamlit UI backend, malformed URLs, missing artifacts | 10 | **PASS** (10/10) |
| [`tests/test_char_ngram_engine.py`](tests/test_char_ngram_engine.py) | Model 4 TF-IDF subword scoring, clean environment | 4 | **PASS** (4/4) |
| [`tests/test_phishguard_engine.py`](tests/test_phishguard_engine.py) | Random Forest pure-Python engine, input bounds | 9 | **PASS** (9/9) |
| [`tests/test_url_training_workflow.py`](tests/test_url_training_workflow.py) | Feature extractor consistency, zero domain leakage | 5 | **PASS** (5/5) |
| **Total Automated Tests** | **Full Project Verification** | **35** | **100% PASS** |

### B. Held-Out Benchmark Evaluation (10,168 Untouched Samples)
Evaluated on the domain-disjoint test partition of the enriched corpus (4,880 Phishing, 5,288 Legitimate; zero registered-domain overlap with training data). Parameter selection ($\alpha = 1.3$, threshold $= 0.55$) was conducted strictly on validation data:

| Metric | Production Random Forest (19 features) | Model 4 Standalone (Char n-grams alone) | Domain-Aware Hybrid Filter (Locked: $\alpha=1.3$, th=0.55) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 61.25% | 92.01% | **94.25%** |
| **Phishing Precision** | 59.45% | 92.45% | **98.82%** |
| **Phishing Recall** | 60.61% | 90.78% | **89.08%** |
| **Phishing F1-Score** | 60.02% | 91.60% | **93.70%** |
| **False Positive Rate (FPR)** | 38.16% | 6.85% | **0.98%** |
| **False Positives (FP)** | 2,018 | 362 | **52** *(85.6% reduction vs M4)* |
| **False Negatives (FN)** | 1,922 | 450 | **533** |
| **Inference Latency** | **0.0336 ms** | **0.0292 ms** | **0.0561 ms** (~17,800 URLs/sec) |

*Full evaluation reports and confusion matrices are documented in [`docs/domain_aware_hybrid_report.json`](docs/domain_aware_hybrid_report.json) and [`docs/final_verification_report.md`](docs/final_verification_report.md).*

### C. Real-World Diagnostic URL Verification
Deterministic verification across representative test cases:

* **Site-Builder & Cloud Phishing Lures (Target: Phishing / Class 0)**:
  * `http://metmask-wallet-io.godaddysites.com` → **Phishing** ($P = 0.8301$, Tenant Isolated)
  * `https://started-iotrexor.squarespace.com/` → **Phishing** ($P = 0.6722$, Tenant Isolated)
  * `http://help-trezzr-help.gitbook.io/` → **Phishing** ($P = 0.8664$, Tenant Isolated)
  * `https://livepage-ldgren.wixstudio.com/en-us` → **Phishing** ($P = 0.5924$, Tenant Isolated)
  * `https://chase-security-verify.firebaseapp.com/auth/` → **Phishing** ($P = 0.8384$, Tenant Isolated)
  * `https://paypal-update-account.pages.dev/login` → **Phishing** ($P = 0.8733$, Tenant Isolated)
* **Legitimate Corporate Services & Technical Docs (Target: Legitimate / Class 1)**:
  * `https://docs.python.org/3/library/urllib.html` → **Legitimate** ($P = 0.5317 < 0.55$, Tranco #761)
  * `https://github.com/login` → **Legitimate** ($P = 0.5300 < 0.55$, Tranco #32)
  * `https://accounts.google.com/signin` → **Legitimate** ($P = 0.3752$, Tranco #1)
  * `https://www.amazon.com/dp/B08N5WRWNW` → **Legitimate** ($P = 0.1886$, Tranco #29)
  * `https://www.squarespace.com/pricing` → **Legitimate** ($P = 0.3934$, Tranco #567)
  * `http://neverssl.com` → **Legitimate** ($P = 0.5038$, Bare HTTP Damping)

---

## ⚠️ Security Caveats & System Limitations

1. **HTTPS / SSL Does Not Mean Legitimate**:
   * A valid SSL certificate or green padlock only guarantees that communication between the browser and server is encrypted.
   * Modern phishing campaigns overwhelmingly operate over valid HTTPS using automated certificate authorities (such as Let's Encrypt or Cloudflare SSL). PhishGuard evaluates lexical structure and reputation, not just encryption scheme.
2. **Static Offline Reputation Snapshot**:
   * The Tranco Top-100k list is bundled as a static offline artifact. Newly registered legitimate services or recently dropped/hijacked domains will not reflect real-time traffic rank shifts without periodic snapshot regeneration.
3. **Keyword Sensitivity on Unranked Domains**:
   * Character n-gram models can trigger false alarms on unranked legitimate domains (rank $> 100,000$) when URLs contain keywords like `login`, `verify`, or `account`.
4. **Finite Multi-Tenant Suffix Registry**:
   * The hybrid engine isolates 73 recognized site-builder and PaaS platforms. Emerging, niche, or regional website builders must be periodically added to [`MULTI_TENANT_SUFFIXES`](src/domain_aware_hybrid_engine.py) to prevent subdomains from inheriting parent domain scores.

---

## 📁 Repository Structure

```text
PhishGuard/
├── app.py                                # Streamlit Web UI (Production & Experimental tabs)
├── requirements.txt                      # Training & development dependencies
├── src/
│   ├── phishguard_engine.py              # Pure-Python Random Forest inference engine
│   ├── url_feature_extractor.py          # 19 deterministic lexical URL feature extractor
│   ├── char_ngram_engine.py              # Pure-Python Character n-gram TF-IDF engine
│   └── domain_aware_hybrid_engine.py     # PSL-aware domain reputation wrapper
├── models/
│   ├── phishguard_url_trees.json         # Active production Random Forest model (50 trees)
│   └── experimental/
│       └── model_char_ngram.json         # Experimental Character n-gram model artifact
├── data/
│   ├── enriched/                         # Master corpus & domain-disjoint split indices
│   └── reputation/
│       ├── tranco_top100k.json           # Offline Tranco research snapshot
│       └── tranco_top100k_metadata.json  # Provenance & checksum metadata
├── scripts/
│   ├── evaluate_domain_aware_hybrid.py   # Benchmark & validation sweep script
│   ├── audit_sitebuilder_reputation.py   # Multi-tenant slipped lure auditor
│   ├── verify_audit_metrics.py           # Mathematical metric verification tool
│   └── verify_tenant_safety.py           # Real-world tenant safety verification suite
├── tests/
│   ├── test_phishguard_engine.py         # Production engine tests (9 tests)
│   ├── test_url_training_workflow.py     # Feature extraction & split tests (5 tests)
│   ├── test_char_ngram_engine.py         # Model 4 standalone tests (4 tests)
│   ├── test_domain_aware_hybrid_engine.py# Hybrid engine unit tests (7 tests)
│   └── test_experimental_preview.py      # App UI backend integration tests (10 tests)
└── docs/
    ├── final_verification_report.md      # Comprehensive audit report & file hashes
    ├── domain_aware_hybrid_report.json   # Full benchmark results and confusion matrices
    └── false_positive_analysis_report.json # False positive categorical breakdown
```

---

## 🚀 Getting Started

### 1. Prerequisites
* Python 3.10, 3.11, or 3.12 (Standard Library).
* [Streamlit](https://streamlit.io/) (for running the web UI).

### 2. Installation
```powershell
# Clone the repository
git clone https://github.com/your-username/PhishGuard.git
cd PhishGuard

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Linux/macOS

# Install Streamlit
pip install streamlit
```

### 3. Run Automated Tests
Execute the complete test suite (35 automated tests):
```powershell
python -m unittest discover -v tests/
```

### 4. Launch the Web Application
```powershell
python -m streamlit run app.py
```
Open your browser to `http://localhost:8501`:
* Use **Check a URL** for the production 19-feature Random Forest model.
* Use **Experimental Hybrid Preview** for the side-by-side character n-gram and Tranco domain reputation analysis.
