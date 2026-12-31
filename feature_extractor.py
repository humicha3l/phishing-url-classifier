"""
feature_extractor.py
--------------------
Turns a URL string into a fixed set of numbers a model can learn from.

The scheme (http/https) and a leading "www." are deliberately ignored. In the
training data they reflect how each list was collected more than whether a site
is safe, and most phishing sites use HTTPS today.
"""

import math
import re
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

SUSPICIOUS_WORDS = [
    'login', 'logon', 'signin', 'verify', 'verification', 'secure', 'security',
    'account', 'update', 'confirm', 'banking', 'payment', 'password', 'webscr',
    'bonus', 'prize', 'support', 'alert', 'suspended', 'billing', 'invoice',
    'wallet', 'unlock', 'recover', 'webmail', 'authenticate', 'helpdesk',
]

# Brands that are often impersonated
BRANDS = [
    'paypal', 'amazon', 'apple', 'icloud', 'microsoft', 'office365', 'outlook',
    'google', 'gmail', 'netflix', 'ebay', 'facebook', 'instagram', 'whatsapp',
    'linkedin', 'twitter', 'dropbox', 'docusign', 'adobe', 'chase',
    'wellsfargo', 'bankofamerica', 'citibank', 'hsbc', 'barclays', 'santander',
    'coinbase', 'binance', 'metamask', 'blockchain', 'dhl', 'fedex', 'usps',
    'steam', 'roblox', 'spotify', 'booking', 'airbnb', 'telegram', 'github',
    'youtube', 'yahoo', 'walmart', 'revolut', 'allegro', 'trezor', 'ledger',
]
BRAND_SET = set(BRANDS)

# A brand's .com counts as official. These are the exceptions: brands that run
# their own country sites, and official domains that are not a .com.
COUNTRY_SITE_BRANDS = {'google', 'amazon', 'ebay', 'yahoo', 'hsbc', 'dhl'}
OTHER_OFFICIAL = {'telegram.org', 'metamask.io', 'trezor.io', 'allegro.pl', 'santander.co.uk',
                  'barclays.co.uk', 'santander.com.br'}

SHORTENERS = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'is.gd', 'buff.ly',
    'rebrand.ly', 'cutt.ly', 'rb.gy', 't.ly', 'shorturl.at', 'tiny.cc', 'qrco.de',
}

# Services where anyone can publish a page under a shared domain
FREE_HOSTS = (
    'github.io', 'gitlab.io', 'pages.dev', 'workers.dev', 'vercel.app',
    'netlify.app', 'web.app', 'firebaseapp.com', 'herokuapp.com', 'weebly.com',
    'weeblysite.com', 'wixsite.com', 'blogspot.com', 'wordpress.com',
    '000webhostapp.com', 'glitch.me', 'framer.website', 'framer.app',
    'framer.wiki', 'webflow.io', 'square.site', 'repl.co', 'replit.app',
    'r2.dev', 'godaddysites.com', 'mystrikingly.com', 'duckdns.org',
    'sites.google.com', 'docs.google.com', 'forms.gle', 'ngrok.io',
    'ngrok-free.app', 'azurewebsites.net', 'onrender.com', 'surge.sh',
)

SUSPICIOUS_TLDS = {
    'xyz', 'tk', 'ml', 'ga', 'cf', 'gq', 'pw', 'top', 'click', 'link', 'work',
    'icu', 'cyou', 'buzz', 'rest', 'loan', 'live', 'online', 'site', 'shop',
    'club', 'vip', 'cfd', 'sbs', 'bond', 'info', 'biz', 'support',
}
SECOND_LEVEL = {'co', 'com', 'org', 'net', 'gov', 'ac', 'edu', 'or', 'ne', 'go', 'gob'}
FREE_CCTLDS = {'tk', 'ml', 'ga', 'cf', 'gq', 'pw', 'cc'}  # cheap or free to register

# Characters commonly swapped to imitate a letter
LOOKALIKES = str.maketrans({'0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's', '7': 't', '8': 'b'})


def calculate_entropy(text: str) -> float:
    """Shannon entropy: higher means more random-looking text."""
    if not text:
        return 0.0
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in Counter(text).values())


def split_url(url: str):
    """Return (host, port, path, query), ignoring scheme, user info and www."""
    text = re.sub(r'^[a-zA-Z][a-zA-Z0-9+.\-]*://', '', str(url).strip())
    try:
        parts = urlsplit('//' + text)
        netloc, path, query = parts.netloc, parts.path, parts.query
    except ValueError:  # e.g. malformed IPv6 brackets
        netloc, _, path = text.partition('/')
        path, _, query = path.partition('?')
        path = '/' + path if path else ''
    host = netloc.rsplit('@', 1)[-1].lower()
    host, _, port = host.partition(':')
    if host.startswith('www.'):
        host = host[4:]
    return host.strip('.'), port, '' if path == '/' else path, query


def is_ip(host: str) -> bool:
    return re.fullmatch(r'\d{1,3}(\.\d{1,3}){3}', host) is not None


def split_host(host: str):
    """Split a host into (subdomain, name, suffix): a.b.co.uk -> ('a', 'b', 'co.uk')."""
    labels = host.split('.')
    if is_ip(host) or len(labels) < 2:
        return '', host, ''
    n = 2 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL else 1
    return '.'.join(labels[:-n - 1]), labels[-n - 1], '.'.join(labels[-n:])


def registered_domain(url: str) -> str:
    """The part of a URL its owner registered, e.g. mail.google.com -> google.com."""
    _, name, suffix = split_host(split_url(url)[0])
    return f'{name}.{suffix}' if suffix else name


def _one_edit_apart(a: str, b: str) -> bool:
    """True if one insert, delete, substitution or adjacent swap turns a into b."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (
            a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    return a[i + 1:] == b[i:] if len(a) > len(b) else a[i:] == b[i + 1:]


def brand_signals(host: str):
    """Return (is_official, brand_misuse, lookalike) for a host name."""
    _, name, suffix = split_host(host)
    last = suffix.split('.')[-1]
    country_site = (name in COUNTRY_SITE_BRANDS and len(last) == 2
                    and last not in FREE_CCTLDS)
    if (name in BRAND_SET and suffix == 'com') or country_site or f'{name}.{suffix}' in OTHER_OFFICIAL:
        return 1, 0, 0

    misuse = lookalike = 0
    for token in filter(None, re.split(r'[.\-_]', host)):
        if token in BRAND_SET or any(len(b) >= 6 and b in token for b in BRANDS):
            misuse = 1
            continue
        plain = token.translate(LOOKALIKES).replace('rn', 'm').replace('vv', 'w')
        if plain != token and any(
                plain == b or (len(b) >= 6 and b in plain) for b in BRANDS):
            lookalike = 1
        elif len(token) >= 6 and any(
                len(b) >= 6 and token[0] == b[0] and _one_edit_apart(token, b) for b in BRANDS):
            lookalike = 1
    return 0, misuse, lookalike


def extract_features(url: str) -> dict:
    """Return a flat dictionary of {feature name: number} for a URL."""
    raw = str(url).strip()
    host, port, path, query = split_url(raw)
    subdomain, name, suffix = split_host(host)
    rest = path + ('?' + query if query else '')
    text = (host + rest).lower()
    official, misuse, lookalike = brand_signals(host)
    free_host = any(host == h or host.endswith('.' + h) for h in FREE_HOSTS)
    vowels = sum(c in 'aeiou' for c in name)
    letters = sum(c.isalpha() for c in name)

    return {
        # Whole URL
        'url_length': len(host + rest),
        'num_digits': sum(c.isdigit() for c in text),
        'num_at_signs': raw.count('@'),
        'num_percent': rest.count('%'),
        'url_entropy': round(calculate_entropy(text), 4),
        'num_suspicious_words': sum(w in text for w in SUSPICIOUS_WORDS),
        # Host
        'host_length': len(host),
        'name_length': len(name),
        'num_subdomains': len(subdomain.split('.')) if subdomain else 0,
        'subdomain_length': len(subdomain),
        'host_hyphens': host.count('-'),
        'host_digits': sum(c.isdigit() for c in host),
        'host_entropy': round(calculate_entropy(host), 4),
        'vowel_ratio': round(vowels / letters, 4) if letters else 0.0,
        'has_ip': int(is_ip(host)),
        'has_port': int(bool(port)),
        'has_punycode': int('xn--' in host),
        'suspicious_tld': int(suffix.split('.')[-1] in SUSPICIOUS_TLDS),
        'is_com': int(suffix == 'com'),
        'is_shortened': int(host in SHORTENERS),
        'free_hosting': int(free_host),
        'host_suspicious_words': sum(w in host for w in SUSPICIOUS_WORDS),
        # Brand impersonation
        'official_brand_domain': int(official and not free_host),
        'brand_in_wrong_domain': misuse,
        'brand_lookalike': lookalike,
        'brand_in_path': int(not official and any(
            len(b) >= 5 and b in rest.lower() for b in BRANDS)),
        # Path and query
        'path_length': len(path),
        'path_depth': len([p for p in path.split('/') if p]),
        'path_hyphens': path.count('-'),
        'path_digits': sum(c.isdigit() for c in path),
        'has_script_file': int(bool(re.search(r'\.(php|html?|aspx?|cgi|exe|zip)$', path.lower()))),
        'query_length': len(query),
        'num_params': len(parse_qsl(query, keep_blank_values=True)),
        'has_redirect': int(bool(re.search(r'https?(:|%3a)', rest.lower()))),
    }


def get_feature_names() -> list:
    """Return the ordered list of feature names."""
    return list(extract_features('http://example.com'))
