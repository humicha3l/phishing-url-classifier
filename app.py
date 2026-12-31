"""
app.py
------
Streamlit web UI for the Phishing URL Classifier.

Run with:
    streamlit run app.py

On first run, if no trained model exists, the app trains it automatically.
Subsequent runs load the saved model from disk (near-instant).
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from feature_extractor import extract_features, get_feature_names
from train import train_and_save


# ─────────────────────────────────────────────────────────────
# Page config — must be the FIRST Streamlit call
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing URL Classifier",
    page_icon="🛡️",
    layout="wide"
)


# ─────────────────────────────────────────────────────────────
# Custom CSS — warm dark theme matching the portfolio
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Dark background */
  .stApp { background-color: #0d0d0d; color: #f0f0f0; }

  /* Input box */
  .stTextInput > div > div > input {
    background-color: #1a1a1a !important;
    color: #f0f0f0 !important;
    border: 1.5px solid #2a2a2a !important;
    border-radius: 8px !important;
    font-size: 1rem !important;
    padding: 12px !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: #f5a623 !important;
    box-shadow: 0 0 0 2px rgba(245,166,35,0.2) !important;
  }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #f5a623, #e8630a) !important;
    color: #000 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 2rem !important;
    font-size: 1rem !important;
  }
  .stButton > button:hover { opacity: 0.88; }

  /* Result banners */
  .result-safe {
    background: rgba(34,197,94,0.1);
    border: 2px solid #22c55e;
    border-radius: 12px;
    padding: 24px 32px;
    text-align: center;
  }
  .result-phishing {
    background: rgba(239,68,68,0.1);
    border: 2px solid #ef4444;
    border-radius: 12px;
    padding: 24px 32px;
    text-align: center;
  }
  .result-title { font-size: 2rem; font-weight: 800; margin: 0; }
  .result-sub   { font-size: 1rem; opacity: 0.8; margin-top: 6px; }

  /* Metric cards */
  .metric-card {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
  }
  .metric-value { font-size: 2rem; font-weight: 800; color: #f5a623; }
  .metric-label { font-size: 0.78rem; color: #707070; text-transform: uppercase; letter-spacing: 1px; }

  /* Feature table */
  .stDataFrame { border-radius: 8px; overflow: hidden; }

  /* History table */
  .history-phish { color: #ef4444; font-weight: 700; }
  .history-safe  { color: #22c55e; font-weight: 700; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #2a2a2a;
  }

  h1, h2, h3 { color: #f0f0f0 !important; }
  .stMarkdown p { color: #a0a0a0; }
  div[data-testid="stMetric"] { background: #1a1a1a; border-radius: 8px; padding: 12px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load or train model
# @st.cache_resource means this only runs ONCE per session,
# not on every page interaction.
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = 'model/phishing_model.pkl'
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            # A model saved by one scikit-learn version may not load in another.
            # Log the reason, then rebuild the model with the installed version.
            print(f"Could not load {model_path}: {type(e).__name__}: {e}. Retraining.")

    with st.spinner("Training the classifier, please wait..."):
        return train_and_save()


# ─────────────────────────────────────────────────────────────
# Classify a URL — returns verdict, confidence, and feature dict
# ─────────────────────────────────────────────────────────────
def classify_url(url: str, model_pkg: dict) -> dict:
    """
    Run the ML model on a URL and return a result dictionary.

    Parameters
    ----------
    url       : str   The URL to classify
    model_pkg : dict  The loaded model package from joblib

    Returns
    -------
    dict with keys: label, confidence, probability, features, risk_level
    """
    model         = model_pkg['model']
    feature_names = model_pkg['feature_names']

    # Extract the same features used during training
    feats = extract_features(url)
    X     = np.array([[feats[f] for f in feature_names]])

    # predict() returns 0 (legit) or 1 (phishing)
    label = model.predict(X)[0]

    # predict_proba() returns [P(legit), P(phishing)]
    proba      = model.predict_proba(X)[0]
    confidence = proba[label] * 100  # confidence in the predicted class
    phish_prob = proba[1] * 100      # probability of being phishing (always useful)

    # Risk level based on phishing probability
    if phish_prob >= 80:
        risk = "High"
    elif phish_prob >= 50:
        risk = "Medium"
    elif phish_prob >= 30:
        risk = "Low"
    else:
        risk = "Very Low"

    return {
        'label':      label,           # 0 = legitimate, 1 = phishing
        'confidence': confidence,
        'phish_prob': phish_prob,
        'risk_level': risk,
        'features':   feats,
    }


# ─────────────────────────────────────────────────────────────
# Initialise session state
# Session state persists across interactions within one browser session.
# ─────────────────────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []   # list of past scan results


# ─────────────────────────────────────────────────────────────
# SIDEBAR — model info + scan history
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Phishing URL Classifier")
    st.markdown("*Built by Michael Henry*")
    st.divider()

    # Load model and show stats
    model_pkg = load_model()
    acc = model_pkg.get('accuracy', 0)
    cv  = model_pkg.get('cv_accuracy', 0)

    st.markdown("**Model Performance**")
    st.markdown(f"- Test Accuracy: **{acc*100:.1f}%**")
    st.markdown(f"- CV Accuracy:   **{cv*100:.1f}%**")
    st.markdown("- Algorithm: Random Forest")
    st.divider()

    # Top features from the model
    st.markdown("**Top 5 Predictive Features**")
    for name, imp in model_pkg.get('feat_importance', [])[:5]:
        st.markdown(f"- `{name}` — {imp:.3f}")
    st.divider()

    # Scan history
    st.markdown(f"**Scan History** ({len(st.session_state.history)} URLs)")
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

    if st.session_state.history:
        for item in reversed(st.session_state.history[-10:]):
            icon  = "🔴" if item['label'] == 1 else "🟢"
            short = item['url'][:40] + "..." if len(item['url']) > 40 else item['url']
            st.markdown(f"{icon} `{short}`")


# ─────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────
st.title("🛡️ Phishing URL Classifier")
st.markdown("Enter a URL below to check whether it is **legitimate** or a **phishing attempt**.")
st.divider()

# ── URL input ────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    url_input = st.text_input(
        label="URL",
        label_visibility="collapsed",
        placeholder="https://example.com or paste any URL here..."
    )
with col_btn:
    analyse_btn = st.button("Analyse", use_container_width=True)

# Example URLs to help the user test
with st.expander("Try an example URL"):
    st.markdown("**Likely legitimate:**")
    st.code("https://www.github.com/humicha3l/portfolio")
    st.markdown("**Likely phishing (fake demo URL — do NOT visit):**")
    st.code("http://paypal-secure-login.xyz/verify?id=abc123&session=xyz999")
    st.code("http://192.168.1.100/account/login.php?token=abc123")

st.divider()

# ── Run classification ───────────────────────────────────────
if analyse_btn and url_input.strip():
    url = url_input.strip()

    with st.spinner("Analysing URL..."):
        time.sleep(0.4)  # brief pause for UX — feels more like real analysis
        result = classify_url(url, model_pkg)

    # Save to history
    st.session_state.history.append({'url': url, **result})

    # ── RESULT BANNER ─────────────────────────────────────────
    if result['label'] == 1:
        st.markdown(f"""
        <div class="result-phishing">
          <p class="result-title" style="color:#ef4444">⚠️ PHISHING DETECTED</p>
          <p class="result-sub">This URL shows signs of being a phishing attempt. Do not visit or enter credentials.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-safe">
          <p class="result-title" style="color:#22c55e">✅ LOOKS LEGITIMATE</p>
          <p class="result-sub">No phishing indicators detected. Always stay cautious online.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── CONFIDENCE METRICS ────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Verdict",       "Phishing" if result['label'] == 1 else "Legitimate")
    with c2:
        st.metric("Confidence",    f"{result['confidence']:.1f}%")
    with c3:
        st.metric("Phishing Risk", f"{result['phish_prob']:.1f}%")
    with c4:
        st.metric("Risk Level",    result['risk_level'])

    # ── PROBABILITY BAR ────────────────────────────────────────
    st.markdown("**Phishing Probability**")
    prob = result['phish_prob'] / 100
    bar_color = "#ef4444" if prob > 0.5 else "#f5a623" if prob > 0.3 else "#22c55e"
    st.markdown(f"""
    <div style="background:#1a1a1a;border-radius:8px;overflow:hidden;height:16px;margin-bottom:8px;">
      <div style="width:{prob*100:.1f}%;background:{bar_color};height:100%;
                  border-radius:8px;transition:width 0.5s ease;"></div>
    </div>
    <p style="color:#707070;font-size:0.8rem;margin-top:4px;">
      {result['phish_prob']:.1f}% phishing probability
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    # ── FEATURE BREAKDOWN ─────────────────────────────────────
    st.markdown("### 🔍 Feature Analysis")
    st.markdown("These are the URL characteristics the model examined:")

    feats = result['features']
    feat_importance = dict(model_pkg.get('feat_importance', []))

    # Build a readable feature table
    rows = []
    for name, value in feats.items():
        importance = feat_importance.get(name, 0)
        # Flag features that indicate risk (non-zero suspicious indicators)
        is_risky = (
            (name in ['has_ip', 'num_at_signs', 'has_redirect', 'is_shortened', 'suspicious_tld',
                      'domain_has_hyphen', 'num_suspicious_words'] and value > 0) or
            (name == 'has_https' and value == 0) or
            (name == 'url_length' and value > 75) or
            (name == 'num_subdomains' and value > 2) or
            (name == 'num_suspicious_words' and value > 0)
        )
        rows.append({
            'Feature':    name,
            'Value':      value,
            'Importance': f"{importance:.4f}",
            'Risk Flag':  "⚠️ Yes" if is_risky else "✅ No",
        })

    feat_df = pd.DataFrame(rows).sort_values('Importance', ascending=False)
    st.dataframe(feat_df, use_container_width=True, hide_index=True)

elif analyse_btn and not url_input.strip():
    st.warning("Please enter a URL to analyse.")

# ─────────────────────────────────────────────────────────────
# SCAN HISTORY TABLE (full, at the bottom)
# ─────────────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.markdown("### 📋 Session Scan History")

    history_rows = []
    for item in reversed(st.session_state.history):
        history_rows.append({
            'URL':         item['url'],
            'Verdict':     "🔴 Phishing"  if item['label'] == 1 else "🟢 Legitimate",
            'Phish %':     f"{item['phish_prob']:.1f}%",
            'Risk Level':  item['risk_level'],
            'Confidence':  f"{item['confidence']:.1f}%",
        })

    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
