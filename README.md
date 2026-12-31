# Phishing URL Classifier

A machine learning web app that analyses a URL and predicts whether it is a **phishing attempt** or a **legitimate website**, powered by a Random Forest classifier.

## Live Demo
[Launch App on Streamlit Cloud](https://phishing-url-classifier-ol4f7cw3nxssamhc3bk4ja.streamlit.app)

## What It Does

Paste any URL into the app and get:
- **Verdict**: Likely legitimate, Suspicious or Phishing
- **Phishing probability** bar
- **Feature breakdown** — every URL signal the model examined
- **Session history** — all URLs checked in the current session

## How It Works

The classifier turns the text of a URL into 34 numerical features:

| Feature category | Examples |
|-----------------|---------|
| URL structure | Length, path depth, IP address as domain |
| Domain analysis | Subdomains, hyphens, randomness, unusual endings |
| Brand impersonation | Brand names on unofficial domains, lookalikes such as `paypa1` |
| Hosting | Link shorteners, free website hosts |
| Suspicious content | Phishing keywords, links that forward elsewhere |

A **Random Forest** (200 trees) is trained on 11,429 real URLs, half of them phishing.
`http`/`https` and `www.` are ignored, because they mostly reflect how the training
lists were collected.

## Accuracy

Measured with 5-fold cross-validation, where no website appears in both training and test data:

| | Flagged (Suspicious or Phishing) | Called Phishing |
|---|---|---|
| Phishing URLs | 85% | 65% |
| Legitimate URLs | 17% | 3.5% |

**Limitations:** the model reads only the URL, never the page. It misses phishing on
ordinary-looking domains and sometimes flags safe links. The training URLs were
published in 2021, so newer tricks may be missed.

## Phishing Patterns Detected

- Brand impersonation (e.g. `paypal-secure-login.xyz`)
- IP address domains (e.g. `http://192.168.1.1/login`)
- Subdomain tricks (e.g. `paypal.com.evil.xyz/verify`)
- Lookalike spellings (e.g. `paypa1.com/signin`)
- Random character domains (e.g. `xk92jfm.top/login`)

## Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/humicha3l/phishing-url-classifier.git
cd phishing-url-classifier

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate       # Mac/Linux
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app (trains the model on first run, in a few seconds)
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Project Structure

```
phishing-url-classifier/
├── app.py                  # Streamlit web UI
├── train.py                # Trains, evaluates and saves the model
├── feature_extractor.py    # URL → numerical features
├── data/
│   └── urls.csv.gz         # Labelled training URLs
├── model/                  # Saved model, created on first run (not in git)
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python** — core language
- **scikit-learn** — Random Forest classifier
- **pandas / numpy** — data processing
- **Streamlit** — web interface
- **joblib** — model serialisation

## Data

Training URLs come from Hannousse & Yahiouche, *Towards benchmark datasets for machine
learning based website phishing detection* (2021), https://doi.org/10.1016/j.engappai.2021.104347,
via [pirocheto/phishing-url](https://huggingface.co/datasets/pirocheto/phishing-url),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the URL and label
columns are kept, with one duplicate removed. The file contains real phishing links: do not open them.

## Disclaimer

This tool is for **educational and research purposes**. Always use professional security tools for production threat detection.
