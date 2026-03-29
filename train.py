"""
train.py
--------
Generates a synthetic training dataset, trains a Random Forest classifier,
evaluates it, and saves the trained model to model/phishing_model.pkl.

Run this once before starting the app:
    python3 train.py

Why synthetic data?
  Real phishing datasets require download agreements or API keys.
  Our synthetic data is built on documented phishing URL patterns from
  cybersecurity research, so the model learns real, meaningful signals.
  You can replace or extend the dataset with real data (e.g. from PhishTank
  or the UCI Phishing Dataset) and re-run this script.
"""

import os
import random
import string
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from feature_extractor import extract_features, get_feature_names

# Fix the random seed so results are reproducible each time you train
random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# SECTION 1 — URL GENERATORS
# Each function returns a URL string with realistic characteristics.
# ---------------------------------------------------------------------------

def random_string(length: int) -> str:
    """Generate a random lowercase alphanumeric string of given length."""
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))


def random_word() -> str:
    """Pick a random common English word (used in legitimate-looking paths)."""
    words = [
        'about', 'contact', 'home', 'index', 'product', 'service',
        'blog', 'news', 'help', 'docs', 'support', 'careers', 'pricing',
        'terms', 'privacy', 'login', 'signup', 'dashboard', 'profile',
        'settings', 'search', 'category', 'article', 'page', 'post'
    ]
    return random.choice(words)


# ── Legitimate URL patterns ──────────────────────────────────────────────────

def generate_legitimate_url() -> str:
    """
    Generate a URL that looks like a real, trustworthy website.

    Characteristics of legitimate URLs:
    - HTTPS
    - Recognisable domain name (real words, no hyphens)
    - Short to medium length
    - Simple path (1–2 levels deep)
    - Clean or no query string
    """
    domains = [
        'google', 'microsoft', 'amazon', 'github', 'stackoverflow',
        'wikipedia', 'bbc', 'nytimes', 'reddit', 'linkedin',
        'apple', 'netflix', 'spotify', 'airbnb', 'dropbox',
        'cloudflare', 'digitalocean', 'stripe', 'twilio', 'shopify',
        'medium', 'notion', 'slack', 'zoom', 'atlassian',
        'mozilla', 'python', 'nodejs', 'ubuntu', 'debian',
        'nasa', 'who', 'un', 'gov', 'nhs'
    ]
    tlds = ['.com', '.org', '.net', '.gov', '.edu', '.co.uk', '.io']

    domain = random.choice(domains)
    tld    = random.choice(tlds)
    scheme = 'https'

    # Build a path: 0–3 segments
    depth = random.randint(0, 3)
    path  = '/'.join(random_word() for _ in range(depth))
    path  = ('/' + path) if path else ''

    # Occasionally add a simple query string
    query = ''
    if random.random() < 0.3:
        key   = random.choice(['page', 'id', 'ref', 'utm_source', 'q'])
        value = random.choice([str(random.randint(1, 999)), random_word()])
        query = f'?{key}={value}'

    return f'{scheme}://www.{domain}{tld}{path}{query}'


def generate_legitimate_url_with_path() -> str:
    """Legitimate URL with a longer path (documentation / article style)."""
    bases = [
        'https://docs.python.org/3/library',
        'https://developer.mozilla.org/en-US/docs/Web',
        'https://learn.microsoft.com/en-us/azure',
        'https://docs.github.com/en/actions',
        'https://stackoverflow.com/questions',
        'https://www.bbc.co.uk/news/technology',
        'https://support.google.com/accounts/answer',
        'https://help.github.com/articles',
        'https://aws.amazon.com/documentation',
    ]
    base = random.choice(bases)
    segments = [random_word() for _ in range(random.randint(1, 3))]
    return base + '/' + '/'.join(segments)


# ── Phishing URL patterns ────────────────────────────────────────────────────

def generate_phishing_url_brand_impersonation() -> str:
    """
    Brand impersonation: mimics a trusted brand but uses a fake domain.
    e.g. paypal-secure-login.xyz  or  amazon.account-verify.com
    """
    brands = ['paypal', 'amazon', 'apple', 'microsoft', 'google',
              'netflix', 'ebay', 'bank', 'chase', 'wellsfargo',
              'instagram', 'facebook', 'twitter', 'linkedin', 'dropbox']
    actions = ['login', 'signin', 'verify', 'secure', 'account',
               'update', 'confirm', 'support', 'alert', 'suspended']
    tlds = ['.xyz', '.tk', '.ml', '.ga', '.top', '.click',
            '.work', '.loan', '.pw', '.info', '.biz']

    brand  = random.choice(brands)
    action = random.choice(actions)
    tld    = random.choice(tlds)
    scheme = random.choice(['http', 'https'])

    # Pattern: paypal-verify.xyz  or  secure-amazon-login.tk
    patterns = [
        f'{brand}-{action}{tld}',
        f'{action}-{brand}{tld}',
        f'{brand}.{action}{tld}',
        f'secure-{brand}-{action}{tld}',
        f'{brand}-{random_string(4)}{tld}',
    ]
    domain = random.choice(patterns)

    # Long query string with fake credentials / tracking IDs
    params = [
        f'id={random_string(8)}',
        f'session={random_string(16)}',
        f'token={random_string(20)}',
        f'user={random_word()}@gmail.com',
        f'redirect=http://real-{brand}.com',
    ]
    query = '?' + '&'.join(random.sample(params, random.randint(2, 4)))

    path_parts = [random.choice(['login', 'verify', 'account', 'secure', 'update', 'webscr'])]
    path = '/' + '/'.join(path_parts)

    return f'{scheme}://{domain}{path}{query}'


def generate_phishing_url_ip() -> str:
    """
    IP-based phishing: uses a raw IP address instead of a domain name.
    e.g. http://192.168.1.1/secure/login.php
    """
    ip = f'{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}'
    paths = ['/login.php', '/secure/login', '/account/verify', '/webscr/login',
             '/update/account', '/confirm/identity', '/payment/verify']
    path = random.choice(paths)

    query_parts = [f'id={random_string(6)}', f'session={random_string(12)}']
    query = '?' + '&'.join(random.sample(query_parts, random.randint(1, 2)))

    return f'http://{ip}{path}{query}'


def generate_phishing_url_subdomain() -> str:
    """
    Subdomain trick: puts the real brand name as a subdomain of an evil domain.
    e.g. paypal.com.verify-account.xyz/login
    """
    brands = ['paypal', 'amazon', 'apple', 'microsoft', 'google',
              'netflix', 'ebay', 'bankofamerica', 'chase']
    tlds   = ['.xyz', '.tk', '.ml', '.ga', '.top', '.ru', '.cn', '.info']

    brand      = random.choice(brands)
    evil_domain= f'secure-{random_string(5)}{random.choice(tlds)}'
    subdomain  = f'{brand}.com'
    full_domain= f'{subdomain}.{evil_domain}'

    path_parts = [random.choice(['login', 'signin', 'verify', 'account', 'update'])]
    path = '/' + '/'.join(path_parts)

    params = [f'ref={random_string(10)}', f'session={random_string(14)}']
    query  = '?' + '&'.join(params)

    return f'http://{full_domain}{path}{query}'


def generate_phishing_url_random() -> str:
    """
    Randomly generated domain — often used in automated phishing kits.
    e.g. xk92jfm.top/login?id=abc123
    """
    domain_len = random.randint(8, 20)
    domain     = random_string(domain_len)
    tld        = random.choice(['.xyz', '.tk', '.top', '.click', '.pw', '.ml'])

    path_options = ['/login', '/signin', '/verify', '/account/login',
                    '/secure/login.php', '/update', '/confirm']
    path  = random.choice(path_options)
    params= [f'id={random_string(random.randint(6,16))}',
             f'token={random_string(random.randint(10,24))}']
    query = '?' + '&'.join(random.sample(params, random.randint(1, 2)))

    return f'http://{domain}{tld}{path}{query}'


def generate_phishing_url_long() -> str:
    """
    Excessively long URL — designed to hide the real domain in the length.
    """
    base   = generate_phishing_url_brand_impersonation().split('?')[0]
    # Append a very long query string
    params = [f'{random_string(6)}={random_string(12)}' for _ in range(random.randint(5, 10))]
    return base + '?' + '&'.join(params)


# ---------------------------------------------------------------------------
# SECTION 2 — BUILD DATASET
# ---------------------------------------------------------------------------

def build_dataset(n_legit: int = 1200, n_phish: int = 1200) -> pd.DataFrame:
    """
    Generate a balanced dataset of legitimate and phishing URLs.

    Parameters
    ----------
    n_legit : int   Number of legitimate URL samples
    n_phish : int   Number of phishing URL samples

    Returns
    -------
    pd.DataFrame   Columns: all feature names + 'label' (0=legit, 1=phish)
    """
    print(f"Generating {n_legit} legitimate URLs and {n_phish} phishing URLs...")

    urls   = []
    labels = []

    # ── Legitimate URLs ──────────────────────────────────────────────────────
    legit_generators = [generate_legitimate_url, generate_legitimate_url_with_path]
    for i in range(n_legit):
        gen = random.choice(legit_generators)
        urls.append(gen())
        labels.append(0)  # 0 = legitimate

    # ── Phishing URLs ────────────────────────────────────────────────────────
    phish_generators = [
        generate_phishing_url_brand_impersonation,  # most common type
        generate_phishing_url_brand_impersonation,  # weighted double
        generate_phishing_url_ip,
        generate_phishing_url_subdomain,
        generate_phishing_url_random,
        generate_phishing_url_long,
    ]
    for i in range(n_phish):
        gen = random.choice(phish_generators)
        urls.append(gen())
        labels.append(1)  # 1 = phishing

    # ── Extract features for every URL ──────────────────────────────────────
    print("Extracting features from URLs...")
    rows = []
    for url in urls:
        row = extract_features(url)
        rows.append(row)

    df        = pd.DataFrame(rows)
    df['url']   = urls
    df['label'] = labels

    # Shuffle the dataset so legitimate and phishing rows are mixed
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# SECTION 3 — TRAIN MODEL
# ---------------------------------------------------------------------------

def train_and_save() -> dict:
    """
    Build the dataset, train a Random Forest classifier, print evaluation
    metrics, and save the model + metadata to model/phishing_model.pkl.

    Returns
    -------
    dict   The saved model package (same object that gets written to disk).
    """

    # Build the training dataset
    df = build_dataset()

    feature_names = get_feature_names()
    X = df[feature_names].values   # feature matrix (numbers only)
    y = df['label'].values         # labels (0 or 1)

    # Split into 80% training and 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set size : {len(X_train)}")
    print(f"Test set size     : {len(X_test)}")
    print("\nTraining Random Forest classifier...")

    # Random Forest — an ensemble of decision trees.
    # n_estimators=200 means 200 trees (more = more accurate but slower to train).
    # class_weight='balanced' handles any slight class imbalance automatically.
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1          # use all CPU cores to speed up training
    )
    model.fit(X_train, y_train)

    # ── Evaluate ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  RESULTS")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc*100:.1f}%")
    print(f"\nDetailed report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))

    # 5-fold cross-validation gives a more reliable accuracy estimate
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"  Cross-validation accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    # Feature importance — which features matter most to the model
    importances = model.feature_importances_
    feat_importance = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1], reverse=True
    )
    print("\n  Top 10 most important features:")
    for name, importance in feat_importance[:10]:
        bar = '█' * int(importance * 100)
        print(f"    {name:<30} {importance:.4f}  {bar}")

    # ── Save ────────────────────────────────────────────────────────────────
    os.makedirs('model', exist_ok=True)

    model_package = {
        'model':          model,
        'feature_names':  feature_names,
        'accuracy':       acc,
        'cv_accuracy':    cv_scores.mean(),
        'feat_importance': feat_importance,
    }

    model_path = 'model/phishing_model.pkl'
    joblib.dump(model_package, model_path)
    print(f"\n  Model saved to: {model_path}")
    print(f"{'='*50}")

    return model_package


# ---------------------------------------------------------------------------
# Run when executed directly: python3 train.py
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    train_and_save()
