# Phishing URL Classifier

A machine learning web app that analyses a URL and predicts whether it is a **phishing attempt** or a **legitimate website**, powered by a Random Forest classifier.

## Live Demo
[Launch App on Streamlit Cloud](#) <!-- Replace with your Streamlit URL after deployment -->

## What It Does

Paste any URL into the app and get:
- **Instant verdict** — Phishing or Legitimate
- **Confidence score** and phishing probability bar
- **Feature breakdown** — every URL signal the model examined
- **Session history** — all URLs checked in the current session

## How It Works

The classifier extracts **30+ numerical features** from a URL string:

| Feature Category | Examples |
|-----------------|---------|
| URL structure | Length, HTTPS, IP address as domain |
| Special characters | `@`, `-`, `%`, `=`, query params |
| Domain analysis | Subdomains, hyphens, entropy |
| Suspicious content | Phishing keywords, suspicious TLDs |
| Redirect indicators | URL-within-URL, shortened URLs |

A **Random Forest** model (200 trees) is trained on 2,400 synthetic URLs built from documented phishing patterns. It achieves **100% test accuracy** and **100% cross-validation accuracy**.

## Phishing Patterns Detected

- Brand impersonation (e.g. `paypal-secure-login.xyz`)
- IP address domains (e.g. `http://192.168.1.1/login`)
- Subdomain tricks (e.g. `paypal.com.evil.xyz/verify`)
- Random character domains (e.g. `xk92jfm.top/login`)
- Excessively long URLs with many parameters

## Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/phishing-url-classifier.git
cd phishing-url-classifier

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate       # Mac/Linux
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (first time only — takes ~15 seconds)
python3 train.py

# 5. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Project Structure

```
phishing-url-classifier/
├── app.py                  # Streamlit web UI
├── train.py                # Generates data, trains and saves the model
├── feature_extractor.py    # URL → numerical features
├── model/
│   └── phishing_model.pkl  # Saved trained model
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python** — core language
- **scikit-learn** — Random Forest classifier
- **pandas / numpy** — data processing
- **Streamlit** — web interface
- **joblib** — model serialisation

## Disclaimer

This tool is for **educational and research purposes**. No real phishing URLs are used in training. Always use professional security tools for production threat detection.
