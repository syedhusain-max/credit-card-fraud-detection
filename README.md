# 💳 Credit Card Fraud Detection

**Flags fraudulent card transactions by combining a deep-learning autoencoder, which learns what "normal" looks like, with XGBoost, which learns from known fraud. It also lets a fraud team choose its own trade-off between catching fraud and blocking good customers.**

[![Live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedhusain-max/credit-card-fraud-detection/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Autoencoder-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-hybrid-green)

![App screenshot](docs/app.png)

---

## The business problem

Only **0.17%** of transactions are fraud: 492 out of 284,807. Two things make this hard:
1. **Accuracy is meaningless.** A model that approves everything is 99.83% accurate and catches zero fraud.
2. **Every alert has a cost.** Missed fraud loses money, and a false alarm blocks a real customer's card. The right balance is a business decision, so the app makes it adjustable.

## What the app does

| Tab | What you can do |
|---|---|
| **Check a transaction** | Pick a random real fraud or normal transaction from the test period → fraud probability, decision, how unusual the autoencoder finds it, the reasons, and whether the model was right |
| **Choose the alert level** | Slide the threshold and see live: frauds caught, % of fraud money caught, customers wrongly blocked |
| **Score a file** | Upload a CSV of transactions → each one flagged or approved, downloadable |
| **How good is the model?** | Comparison of all three approaches, PR curves, error distribution, confusion matrix |

## How it's built

| Step | Details |
|---|---|
| **Data** | 284,807 European card transactions over two days (ULB / Worldline). V1–V28 are anonymised PCA features |
| **Split** | **By time**: train on the first 60%, tune on the next 20%, test on the **last 20%**. This mirrors reality (train on the past, predict the future) and avoids the optimistic results a random split gives |
| **1. Autoencoder** | Keras, 30→20→8→20→30, trained **only on normal transactions**. Fraud reconstructs badly, so its error is high. It needs no fraud labels at all |
| **2. XGBoost** | Supervised, `scale_pos_weight` for the imbalance, early stopping on validation PR-AUC |
| **3. Hybrid (served)** | XGBoost with the autoencoder's error added as an extra feature |
| **Metrics** | PR-AUC (the right metric for rare events), recall, precision, **fraud money caught**, **false alarms per 10,000 transactions** |
| **Deployment** | Streamlit Community Cloud. The autoencoder is exported to plain NumPy (checked to match Keras exactly), so the app needs no TensorFlow and starts fast |

## Results (last 20% of transactions in time)

<!-- Paste outputs/RESULTS.md here after training -->
| Model | PR-AUC | ROC-AUC | Precision | Recall | Fraud caught | False alarms / 10k |
|---|---|---|---|---|---|---|
| Autoencoder (unsupervised) | _fill in_ | | | | | |
| XGBoost | _fill in_ | | | | | |
| Hybrid: XGBoost + autoencoder | _fill in_ | | | | | |

<p float="left">
  <img src="outputs/pr_curves.png" width="49%" />
  <img src="outputs/autoencoder_error.png" width="49%" />
</p>

## Honest limitations

- **Two days of data from 2013.** Fraud tactics change, so a real system needs frequent retraining and drift monitoring.
- **Anonymised features.** The reasons shown are real model contributions, but V1–V28 can't be explained in business terms. A bank would use named features such as merchant, country and device.
- **A small test set of frauds** (the last 20% in time). The numbers can move a few points with a different split; that's normal with rare events.
- **The autoencoder's error on training data** is slightly lower than on new data, because it has seen those transactions. Both averages are recorded in `metrics.json` so the gap is visible.

## Project structure

```
credit-card-fraud-detection/
├── streamlit_app.py            # the live app
├── src/features.py             # shared data preparation + NumPy autoencoder
├── src/train.py                # trains and compares all 3 approaches
├── notebooks/train_colab.ipynb # one-click training in Google Colab
├── models/                     # xgb_hybrid.json, autoencoder.npz, model_info.json, test_scores.npz
├── outputs/                    # charts, metrics.json, RESULTS.md
├── data/sample_transactions.csv
├── requirements.txt            # app (Streamlit Cloud)
└── requirements-train.txt      # training
```

## Run it yourself

```bash
pip install -r requirements-train.txt
python src/train.py --data path/to/creditcard.csv
streamlit run streamlit_app.py
```

## Tech stack

Python · pandas · NumPy · TensorFlow / Keras (autoencoder) · XGBoost · scikit-learn · Matplotlib · Streamlit · Google Colab

## Credits

Dataset: "Credit Card Fraud Detection" by the Machine Learning Group, Université Libre de Bruxelles (ULB) and Worldline, on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). A small sample of test transactions is included here for the demo.

Built by **Syed Mudassir Husain** · [LinkedIn](https://www.linkedin.com/in/YOUR-LINKEDIN)
