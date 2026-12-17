# How to put the Fraud Detector live: step by step

Total time: about **1 hour**. Training takes ~10–15 minutes, and no GPU is needed. Everything is free.

---

## Step 1: Put the code on GitHub (10 min)

1. github.com → **+** → **New repository** → name it **`credit-card-fraud-detection`** → **Public** → **Create repository**.
2. Click **"uploading an existing file"**.
3. Unzip `credit-card-fraud-detection.zip`, open the folder and drag **everything inside it** into the upload box: `src`, `notebooks`, `models`, `outputs`, `data` and all the files. On Mac, press `Cmd + Shift + .` in Finder to show `.gitignore`.
4. Click **Commit changes**.

## Step 2: Train in Colab (15–20 min)

1. In your repo, open `notebooks/train_colab.ipynb` and click **Open in Colab**. Or go to colab.research.google.com → **GitHub** tab → paste your repo link.
2. In the first code cell, change `YOUR-USERNAME` to your GitHub username.
3. **Runtime → Run all.**
4. **The dataset step:** if a file picker appears, the automatic download didn't work. In that case:
   - Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (free sign-in), click **Download** and unzip it.
   - Upload `creditcard.csv` (about 150 MB, so it takes a few minutes).
5. At the end it downloads **`fraud-results.zip`**.

> Any red error? Copy it and send it to me.

## Step 3: Add the trained model to GitHub (5 min)

1. Unzip `fraud-results.zip`. It contains `models`, `outputs` and `data`.
2. In your repo: **Add file → Upload files**. Drag in the folders **`models`**, **`outputs`** and **`data`**, and let it replace the placeholder files.
3. **Commit changes.**

## Step 4: Deploy the live app (10 min)

1. Go to **share.streamlit.io** and sign in **with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub**.
   - Repository: `YOUR-USERNAME/credit-card-fraud-detection`
   - Branch: `main`
   - Main file path: `streamlit_app.py`
   - App URL: for example `card-fraud-detector`
   - **Advanced settings → Python version: 3.12**
3. Click **Deploy**. After 2–4 minutes you have a live link.
4. Test it:
   - Click **"Random fraud transaction"** a few times.
   - Move the slider on **Choose the alert level**.
   - On **Score a file**, download the sample and upload it back.

## Step 5: Finish the README (15 min)

1. Screenshot the app (the alert-level tab looks great) and upload it as **`docs/app.png`**. To make the folder, type `docs/app.png` as the file name when uploading.
2. Edit `README.md`:
   - Paste the table from `outputs/RESULTS.md` into **Results**.
   - Replace `YOUR-APP`, `YOUR-USERNAME` and `YOUR-LINKEDIN`.
3. Repo page → ⚙️ next to **About** → set the Website to your app link. Add these topics: `fraud-detection`, `anomaly-detection`, `autoencoder`, `deep-learning`, `xgboost`, `imbalanced-data`, `streamlit`.

## Step 6: Resume and LinkedIn

**Resume bullet.** Use your real numbers from `RESULTS.md`:

> **Credit Card Fraud Detection**: Built a hybrid fraud detector on 284,807 card transactions (0.17% fraud), combining a TensorFlow autoencoder trained only on normal transactions with XGBoost. On a time-based test split it caught **X%** of fraud (**X%** of fraud value) with **X** false alarms per 10,000 transactions. Deployed a Streamlit app with an adjustable alert threshold that shows the business trade-off live. *[Live app] · [GitHub]*

**LinkedIn post (short):**

> 99.8% accurate, and it catches zero fraud. That's what happens when only 0.17% of transactions are fraud. 💳
> So I built a fraud detector the right way:
> • An autoencoder (deep learning) learns what *normal* looks like, with no fraud labels needed
> • XGBoost combines that with known fraud patterns
> • Tested on *future* transactions, not a random split
> • A slider lets you choose: catch more fraud, or block fewer real customers
> Live demo: [link] · Code: [link]

## Interview prep: likely questions

- **Why not accuracy?** With 0.17% fraud, "approve everything" scores 99.83%. I used PR-AUC, recall, precision and the money caught.
- **Why split by time?** A random split lets the model peek at the future and inflates scores. Fraud detection always predicts tomorrow from yesterday.
- **What does the autoencoder add?** It learns normal behaviour without labels, so it can flag *new* fraud patterns that XGBoost has never seen labelled examples of.
- **How did you handle the imbalance?** I used `scale_pos_weight` in XGBoost and chose the threshold on validation data instead of using 0.5. I didn't oversample with SMOTE, because on this data it often adds noise and the threshold does the real work.
- **How do you choose the threshold in real life?** From costs: average fraud loss vs the cost of reviewing an alert and of annoying a customer. The app's slider shows exactly that trade-off.
- **Why export the autoencoder to NumPy?** The app only needs a forward pass. Dropping TensorFlow makes the deployment smaller, faster to start and cheaper, and I verified the outputs match.
- **What would you do in production?** Retrain on a schedule, monitor drift and alert volumes, add real features (merchant, device, velocity), and keep a feedback loop from the review team's decisions.
