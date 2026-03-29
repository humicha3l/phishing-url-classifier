"""
feature_extractor.py
--------------------
Extracts numerical features from a URL string so that a machine learning
model can classify it as phishing or legitimate.

Why features instead of the raw URL?
  ML models work with numbers, not strings. We convert URL properties
  (length, special characters, suspicious words, etc.) into a fixed-size
  list of numbers that the model can learn from.

Each function here returns a Python dict of {feature_name: value}.
"""

import re
import math
from urllib.parse import urlparse, parse_qs
from collections import Counter


# ---------------------------------------------------------------------------
# Helper: Shannon Entropy
# Measures how "random" or unpredictable a string is.
# Phishing URLs often contain randomly generated strings (high entropy).
# Legitimate URLs tend to use real words (lower entropy).
# Formula: H = -Σ p(c) * log2(p(c))  for each unique character c
# ---------------------------------------------------------------------------
def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = Counter(text)
    total = len(text)
    return -sum((f / total) * math.log2(f / total) for f in freq.values())


# ---------------------------------------------------------------------------
# Main feature extractor
# ---------------------------------------------------------------------------
def extract_features(url: str) -> dict:
    """
    Take a URL string and return a dictionary of numerical features.

    Parameters
    ----------
    url : str
        The URL to analyse (e.g. "http://paypal-login.xyz/verify?id=1234")

    Returns
    -------
    dict
        A flat dictionary where keys are feature names and values are numbers.
        Example: {'url_length': 42, 'has_https': 0, 'num_hyphens': 2, ...}
    """

    features = {}
    url_str = str(url).strip()

    # ── Parse the URL into its components ───────────────────────────────────
    # urlparse splits "https://sub.example.com:8080/path?q=1" into:
    #   scheme  = "https"
    #   netloc  = "sub.example.com:8080"  (domain + optional port)
    #   path    = "/path"
    #   query   = "q=1"
    try:
        # Add http:// if missing so urlparse works correctly
        to_parse = url_str if '://' in url_str else 'http://' + url_str
        parsed   = urlparse(to_parse)
        domain   = parsed.netloc.lower().split(':')[0]  # strip port from domain
        path     = parsed.path
        query    = parsed.query
        scheme   = parsed.scheme.lower()
    except Exception:
        domain = path = query = scheme = ''

    # ── 1. URL-level features ───────────────────────────────────────────────

    # Total length of the URL — phishing URLs tend to be long
    features['url_length'] = len(url_str)

    # Whether the URL uses HTTPS (secure) or plain HTTP
    # Phishing sites often skip SSL or use fake certs
    features['has_https'] = 1 if scheme == 'https' else 0

    # IP address used instead of a domain name — a classic phishing indicator
    # e.g. http://192.168.1.1/login instead of http://mybank.com/login
    features['has_ip'] = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}', domain) else 0

    # ── 2. Special character counts ────────────────────────────────────────
    # These help catch encoding tricks and complex query strings

    features['num_dots']           = url_str.count('.')
    features['num_hyphens']        = url_str.count('-')
    features['num_underscores']    = url_str.count('_')
    features['num_slashes']        = url_str.count('/')
    features['num_question_marks'] = url_str.count('?')
    features['num_equal_signs']    = url_str.count('=')

    # @ in URL can be used to confuse browsers: http://evil.com@real.com/
    features['num_at_signs']   = url_str.count('@')
    features['num_ampersands'] = url_str.count('&')

    # % indicates URL encoding — sometimes used to hide characters
    features['num_percent']    = url_str.count('%')

    # High digit count in domain = often auto-generated phishing URL
    features['num_digits'] = sum(c.isdigit() for c in url_str)

    # ── 3. Domain-level features ────────────────────────────────────────────

    features['domain_length'] = len(domain)

    # Number of subdomains — e.g. "login.secure.paypal.com.evil.xyz" has many
    # We subtract 2 for the registered domain + TLD (e.g. "evil" + "xyz")
    domain_clean = domain.replace('www.', '')
    parts = domain_clean.split('.')
    features['num_subdomains'] = max(0, len(parts) - 2)

    # Non-standard port (e.g. :8080) is unusual for legitimate sites
    features['has_port'] = 1 if re.search(r':\d+', parsed.netloc if parsed else '') else 0

    # Hyphens in the domain often signal brand impersonation
    # e.g. "pay-pal-login.com" vs "paypal.com"
    features['domain_has_hyphen'] = 1 if '-' in domain else 0

    # Number of hyphens specifically in the domain (not the path)
    features['domain_hyphen_count'] = domain.count('-')

    # ── 4. Suspicious keyword count ────────────────────────────────────────
    # These are words commonly found in phishing URLs to trick users
    suspicious_words = [
        'login', 'signin', 'verify', 'secure', 'account', 'update',
        'confirm', 'banking', 'payment', 'password', 'webscr', 'cmd',
        'free', 'lucky', 'bonus', 'click', 'win', 'prize',
        'paypal', 'amazon', 'apple', 'microsoft', 'google',
        'netflix', 'bank', 'ebay', 'support', 'alert', 'suspended'
    ]
    url_lower = url_str.lower()
    features['num_suspicious_words'] = sum(w in url_lower for w in suspicious_words)

    # ── 5. Entropy — measures randomness ────────────────────────────────────

    # Full URL entropy — randomly generated URLs score high
    features['url_entropy'] = round(calculate_entropy(url_str), 4)

    # Domain-only entropy — e.g. "xk92jf.xyz" is highly random
    features['domain_entropy'] = round(calculate_entropy(domain), 4)

    # ── 6. Path features ────────────────────────────────────────────────────

    features['path_length'] = len(path)

    # Path depth = number of directory levels: /a/b/c → depth 3
    features['path_depth'] = len([x for x in path.split('/') if x])

    # ── 7. Query string features ────────────────────────────────────────────

    features['query_length'] = len(query)

    # Number of query parameters — phishing URLs often pass lots of params
    features['num_params'] = len(parse_qs(query)) if query else 0

    # ── 8. Redirect indicator ──────────────────────────────────────────────
    # URL-within-a-URL trick: http://evil.com/redirect?url=http://bank.com
    features['has_redirect'] = 1 if url_str.count('http') > 1 else 0

    # ── 9. URL shortener ───────────────────────────────────────────────────
    # Shortened URLs hide the real destination — common in phishing campaigns
    shorteners = ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly', 'is.gd', 'buff.ly']
    features['is_shortened'] = 1 if any(s in domain for s in shorteners) else 0

    # ── 10. Suspicious TLD ─────────────────────────────────────────────────
    # Some TLDs are disproportionately used for phishing due to low cost / anonymity
    suspicious_tlds = ['.xyz', '.tk', '.ml', '.ga', '.cf', '.gq',
                       '.pw', '.top', '.click', '.link', '.work']
    features['suspicious_tld'] = 1 if any(domain.endswith(t) for t in suspicious_tlds) else 0

    return features


def get_feature_names() -> list:
    """Return the ordered list of feature names (matches extract_features output)."""
    return list(extract_features("http://example.com").keys())
