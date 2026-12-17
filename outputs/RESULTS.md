| Model | PR-AUC | ROC-AUC | Precision | Recall | Fraud caught | False alarms / 10k |
|---|---|---|---|---|---|---|
| Autoencoder (unsupervised) | 0.132 | 0.933 | 23.5% | 36.0% | 27/75 | 15.5 |
| XGBoost | 0.803 | 0.981 | 89.1% | 76.0% | 57/75 | 1.2 |
| Hybrid: XGBoost + autoencoder | 0.804 | 0.976 | 93.2% | 73.3% | 55/75 | 0.7 |

Test set: the last 20% of transactions in time (56,962 transactions, 75 frauds).
Hybrid model: catches **73%** of frauds and **52%** of the fraud money, with **0.7** false alarms per 10,000 normal transactions.
