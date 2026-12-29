"""
PhishGuard package initialization.
"""
from .phishguard_engine import PhishGuardEngine

try:
    from .char_ngram_engine import CharNgramEngine
    from .domain_aware_hybrid_engine import DomainAwareHybridEngine
    from .url_feature_extractor import extract_url_features
except (ImportError, ValueError):
    try:
        from src.char_ngram_engine import CharNgramEngine
        from src.domain_aware_hybrid_engine import DomainAwareHybridEngine
        from src.url_feature_extractor import extract_url_features
    except ImportError:
        CharNgramEngine = None
        DomainAwareHybridEngine = None
        extract_url_features = None

__all__ = ["PhishGuardEngine"]
if CharNgramEngine is not None:
    __all__.append("CharNgramEngine")
if DomainAwareHybridEngine is not None:
    __all__.append("DomainAwareHybridEngine")
if extract_url_features is not None:
    __all__.append("extract_url_features")
