"""
train.py
--------
Trains the phishing classifier on real URLs and saves it to the model folder.

Run with:
    python3 train.py

Data: data/urls.csv.gz, 11,429 labelled URLs from Hannousse & Yahiouche (2021),
https://doi.org/10.1016/j.engappai.2021.104347 (CC BY 4.0).
"""

import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from feature_extractor import extract_features, get_feature_names, registered_domain

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, 'data', 'urls.csv.gz')

# A saved model only loads reliably in the scikit-learn version that made it,
# so the version is part of the file name.
MODEL_PATH = os.path.join(HERE, 'model', f'phishing_model-sklearn-{sklearn.__version__}.pkl')

# Phishing probability at which each verdict starts
SUSPICIOUS_AT = 0.5
PHISHING_AT = 0.7


def phishing_probability(model, feature_names, urls) -> np.ndarray:
    """Score URLs from 0 (looks legitimate) to 1 (looks like phishing)."""
    rows = [extract_features(u) for u in urls]
    X = np.array([[r[f] for f in feature_names] for r in rows], dtype=float)
    proba = model.predict_proba(X)[:, 1]
    # A brand's own domain is not impersonating it, however odd the path looks.
    # Links that forward elsewhere are excluded, as they can hide a phishing page.
    trusted = np.array([bool(r['official_brand_domain'] and not r['has_redirect']) for r in rows])
    return np.where(trusted, np.minimum(proba, 0.1), proba)


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)


def evaluate(urls, X, y, feature_names) -> dict:
    """
    5-fold cross-validation in which no website appears in both training and
    test data, so the scores reflect sites the model has never seen.
    """
    groups = np.array([registered_domain(u) for u in urls])
    proba = np.zeros(len(y))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in folds.split(X, y, groups):
        model = build_model().fit(X[train_idx], y[train_idx])
        proba[test_idx] = phishing_probability(model, feature_names, urls[test_idx])

    legit, phish = proba[y == 0], proba[y == 1]
    return {
        'accuracy': float(((proba >= SUSPICIOUS_AT) == y).mean()),
        'caught': float((phish >= SUSPICIOUS_AT).mean()),
        'false_alarms': float((legit >= SUSPICIOUS_AT).mean()),
        'caught_as_phishing': float((phish >= PHISHING_AT).mean()),
        'false_phishing': float((legit >= PHISHING_AT).mean()),
    }


def train_and_save() -> dict:
    """Train, evaluate and save the model. Returns the saved package."""
    data = pd.read_csv(DATA_PATH)
    urls, y = data['url'].to_numpy(dtype=object), data['label'].to_numpy()
    feature_names = get_feature_names()
    X = np.array([list(extract_features(u).values()) for u in urls], dtype=float)

    print(f'Training on {len(y)} URLs...')
    metrics = evaluate(urls, X, y, feature_names)
    model = build_model().fit(X, y)
    importance = sorted(zip(feature_names, model.feature_importances_.tolist()),
                        key=lambda item: item[1], reverse=True)

    package = {
        'model': model,
        'feature_names': feature_names,
        'metrics': metrics,
        'feat_importance': importance,
    }
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(package, MODEL_PATH, compress=3)

    print('Results on websites the model has not seen:')
    for name, value in metrics.items():
        print(f'  {name:<20} {value * 100:.1f}%')
    print(f'Saved to {MODEL_PATH}')
    return package


if __name__ == '__main__':
    train_and_save()
