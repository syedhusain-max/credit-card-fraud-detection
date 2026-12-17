"""Credit Card Fraud Detection: Streamlit app.

Run locally:  streamlit run streamlit_app.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from features import LABEL, RAW_COLUMNS, NumpyAutoencoder, to_features

st.set_page_config(page_title="Card Fraud Detector", page_icon="💳", layout="wide")

NICE = {
    "log_amount": "Amount",
    "hour": "Time of day",
    "ae_error": "Autoencoder: how unusual",
}


@st.cache_resource
def load():
    booster = xgb.Booster()
    booster.load_model(str(ROOT / "models" / "xgb_hybrid.json"))
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    ae = NumpyAutoencoder(ROOT / "models" / "autoencoder.npz")
    test = dict(np.load(ROOT / "models" / "test_scores.npz"))
    sample = pd.read_csv(ROOT / "data" / "sample_transactions.csv")
    return booster, info, ae, test, sample


BOOSTER, INFO, AE, TEST, SAMPLE = load()
THRESHOLD = INFO["threshold"]


def score(df: pd.DataFrame):
    feats = to_features(df)
    err = AE.error(feats.to_numpy())
    dm = xgb.DMatrix(
        np.column_stack([feats.to_numpy(), err]), feature_names=INFO["features"]
    )
    return BOOSTER.predict(dm), err, BOOSTER.predict(dm, pred_contribs=True)[:, :-1]


def unusual_text(err: float) -> str:
    pct = INFO["ae_error_percentiles"]
    for p in ("99.9", "99", "90", "50"):
        if err >= pct[p]:
            return f"more unusual than {p}% of normal transactions"
    return "looks like a typical normal transaction"


def show_tradeoff():
    """Hybrid vs XGBoost alone, read from the real outputs/metrics.json (no typed-in numbers)."""
    path = ROOT / "outputs" / "metrics.json"
    if not path.exists():
        return
    models = json.loads(path.read_text()).get("models", {})
    xg = models.get("XGBoost")
    hy = models.get("Hybrid: XGBoost + autoencoder")
    if not xg or not hy:
        return

    st.subheader("Did adding the autoencoder help? An honest comparison")
    st.write(
        "Both models below use their own default alert level, chosen on validation data. "
        "Green arrows mean the hybrid is better than XGBoost alone; red arrows mean it is worse."
    )
    fa_diff = hy["false_alarms"] - xg["false_alarms"]
    caught_diff = hy["frauds_caught"] - xg["frauds_caught"]
    # Differences of the rounded percentages, so they always match the numbers shown.
    money_diff = round(hy["fraud_amount_caught_pct"] * 100) - round(
        xg["fraud_amount_caught_pct"] * 100
    )
    prec_diff = round(hy["precision"] * 100) - round(xg["precision"] * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Customers wrongly blocked",
        f"{hy['false_alarms']}",
        delta=f"{fa_diff:+d} vs XGBoost ({xg['false_alarms']})",
        delta_color="inverse",
    )
    c2.metric(
        "Alerts that are real fraud",
        f"{hy['precision']:.0%}",
        delta=f"{prec_diff:+.0f} pts vs XGBoost ({xg['precision']:.0%})",
    )
    c3.metric(
        "Frauds caught",
        f"{hy['frauds_caught']} of {hy['frauds_total']}",
        delta=f"{caught_diff:+d} vs XGBoost ({xg['frauds_caught']})",
    )
    c4.metric(
        "Fraud money caught",
        f"{hy['fraud_amount_caught_pct']:.0%}",
        delta=f"{money_diff:+.0f} pts vs XGBoost ({xg['fraud_amount_caught_pct']:.0%})",
    )

    gains, costs = [], []
    (gains if fa_diff < 0 else costs if fa_diff > 0 else []).append(
        f"{abs(fa_diff)} {'fewer' if fa_diff < 0 else 'more'} customers wrongly blocked"
    )
    (gains if prec_diff > 0 else costs if prec_diff < 0 else []).append(
        f"alerts {'more' if prec_diff > 0 else 'less'} often real fraud "
        f"({hy['precision']:.0%} vs {xg['precision']:.0%})"
    )
    (gains if caught_diff > 0 else costs if caught_diff < 0 else []).append(
        f"{abs(caught_diff)} {'more' if caught_diff > 0 else 'fewer'} frauds caught"
    )
    (gains if money_diff > 0 else costs if money_diff < 0 else []).append(
        f"{abs(money_diff):.0f} points {'more' if money_diff > 0 else 'less'} of the fraud money caught"
    )
    lines = []
    if gains:
        lines.append("**What the autoencoder adds:** " + ", ".join(gains) + ".")
    if costs:
        lines.append("**What it costs:** " + ", ".join(costs) + ".")
    lines.append(
        "Neither model is simply 'better'. A bank that cares most about not annoying good "
        "customers would prefer the hybrid; one that cares most about stopping fraud losses "
        "might prefer XGBoost alone, or lower the hybrid's alert level in the "
        "**Choose the alert level** tab."
    )
    st.info("\n\n".join(lines))


# ------------------------------------------------------------------------------ page
st.title("💳 Credit Card Fraud Detector")
st.caption(
    "A deep-learning **autoencoder** learns what normal card transactions look like, and **XGBoost** "
    "combines that 'unusualness' signal with the transaction's features. Trained on 284,807 real "
    "European card transactions, where only 0.17% are fraud."
)

tab_check, tab_threshold, tab_file, tab_model = st.tabs(
    [
        "Check a transaction",
        "Choose the alert level",
        "Score a file",
        "How good is the model?",
    ]
)

frauds = SAMPLE.index[SAMPLE[LABEL] == 1].to_numpy()
normals = SAMPLE.index[SAMPLE[LABEL] == 0].to_numpy()
rng = np.random.default_rng()


def pick(kind):
    pool = frauds if kind == "fraud" and len(frauds) else normals
    st.session_state["row"] = int(rng.choice(pool))


if "row" not in st.session_state:
    pick("fraud")

with tab_check:
    st.write(
        "Pick a real transaction from the **test period**, which the model never saw during training."
    )
    b1, b2, _ = st.columns([1, 1, 2])
    b1.button(
        "🎲 Random normal transaction",
        on_click=pick,
        args=("normal",),
        use_container_width=True,
    )
    b2.button(
        "🎲 Random fraud transaction",
        on_click=pick,
        args=("fraud",),
        use_container_width=True,
    )

    row = SAMPLE.loc[[st.session_state["row"]]]
    prob, err, contribs = score(row)
    prob, err = float(prob[0]), float(err[0])
    flagged = prob >= THRESHOLD
    actual_fraud = int(row[LABEL].iloc[0]) == 1

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.subheader("Transaction")
        t = row.iloc[0]
        st.metric("Amount", f"{t['Amount']:,.2f}")
        st.metric(
            "Time of day",
            f"{int(t['Time'] // 3600 % 24):02d}:{int(t['Time'] // 60 % 60):02d}",
        )
        st.subheader("Decision")
        st.metric("Fraud probability", f"{prob:.1%}")
        if flagged:
            st.error("🚫 **Flag for review**: likely fraud")
        else:
            st.success("✅ **Approve**: looks normal")
        st.write(f"Autoencoder: this transaction is **{unusual_text(err)}**.")
        right_call = flagged == actual_fraud
        st.info(
            f"Actually: **{'Fraud' if actual_fraud else 'Normal'}**. "
            + (
                "The model got it right ✔️"
                if right_call
                else "The model got this one wrong ✖️"
            )
        )
    with right:
        st.subheader("Why? What pushed the score up or down")
        names = [NICE.get(f, f"{f} (anonymised)") for f in INFO["features"]]
        order = np.argsort(np.abs(contribs[0]))[::-1][:8][::-1]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(
            [names[i] for i in order],
            contribs[0][order],
            color=["#d64545" if contribs[0][i] > 0 else "#2e8b57" for i in order],
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("← towards normal        towards fraud →")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "V1–V28 are anonymised by the bank (PCA components) to protect cardholders, so they have no "
            "plain-English meaning. In a real deployment, they would be named features such as merchant, "
            "country or device."
        )

with tab_threshold:
    st.subheader(
        "Every fraud team has to choose: catch more fraud, or annoy fewer customers?"
    )
    st.write(
        "Move the slider to change when a transaction gets flagged. The numbers are measured on "
        f"**{len(TEST['y']):,} real future transactions** the model never trained on."
    )
    level = st.slider(
        "Flag a transaction when fraud probability is at least",
        0.01,
        0.99,
        float(np.clip(round(THRESHOLD, 2), 0.01, 0.99)),
        0.01,
    )
    y_t, amt, p_t = TEST["y"].astype(bool), TEST["amount"], TEST["prob"]
    flag = p_t >= level
    caught, missed, false_alarms = (
        int((flag & y_t).sum()),
        int((~flag & y_t).sum()),
        int((flag & ~y_t).sum()),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frauds caught", f"{caught} of {caught + missed}")
    m2.metric(
        "Fraud money caught", f"{amt[flag & y_t].sum() / max(amt[y_t].sum(), 1e-9):.0%}"
    )
    m3.metric("Customers wrongly blocked", f"{false_alarms:,}")
    m4.metric(
        "Alerts that are real fraud", f"{caught / max(caught + false_alarms, 1):.0%}"
    )

    grid = np.linspace(0.01, 0.99, 99)
    recall = [((p_t >= g) & y_t).sum() / max(y_t.sum(), 1) for g in grid]
    precision = [((p_t >= g) & y_t).sum() / max((p_t >= g).sum(), 1) for g in grid]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(grid, recall, label="share of fraud caught (recall)")
    ax.plot(grid, precision, label="share of alerts that are real fraud (precision)")
    ax.axvline(level, color="black", ls="--", lw=1, label="your setting")
    ax.axvline(THRESHOLD, color="grey", ls=":", lw=1, label="model's default")
    ax.set(xlabel="alert level", ylim=(0, 1.02))
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_file:
    st.subheader("Score a batch of transactions")
    st.write(
        "Upload a CSV with the same columns as the dataset: `Time`, `V1` … `V28`, `Amount`."
    )
    st.download_button(
        "Download a sample file",
        (ROOT / "data" / "sample_transactions.csv").read_bytes(),
        "sample_transactions.csv",
        "text/csv",
    )
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            probs, errs, _ = score(df)
        except (
            ValueError,
            KeyError,
            UnicodeDecodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as e:
            st.error(f"Could not score this file: {e}")
        else:
            df.insert(0, "fraud_probability", probs.round(4))
            df.insert(1, "decision", np.where(probs >= THRESHOLD, "FLAG", "approve"))
            df = df.sort_values("fraud_probability", ascending=False)
            st.metric(
                "Flagged for review",
                f"{int((probs >= THRESHOLD).sum())} of {len(df):,}",
            )
            cols = ["fraud_probability", "decision", "Time", "Amount"] + (
                ["Class"] if "Class" in df else []
            )
            st.dataframe(df[cols], use_container_width=True, hide_index=True)
            st.download_button(
                "Download scored file",
                df.to_csv(index=False).encode(),
                "scored_transactions.csv",
                "text/csv",
            )

with tab_model:
    st.subheader(
        "Three approaches, tested on later transactions than they were trained on"
    )
    results = ROOT / "outputs" / "RESULTS.md"
    if results.exists():
        st.markdown(results.read_text())
    show_tradeoff()
    for name, caption in [
        ("pr_curves.png", "Precision vs recall for all three approaches"),
        (
            "autoencoder_error.png",
            "Fraud looks 'unusual' to the autoencoder, which never saw fraud while training",
        ),
        ("confusion_matrix.png", "Hybrid model: right and wrong decisions"),
    ]:
        path = ROOT / "outputs" / name
        if path.exists():
            st.image(str(path), caption=caption)
    st.info(
        "**Limits:** one public dataset covering two days in 2013, with anonymised features. Fraud patterns "
        "change over time, so a real system needs regular retraining and monitoring. This is a portfolio demo."
    )

missing = [c for c in RAW_COLUMNS if c not in SAMPLE.columns]
if missing:
    st.warning(f"Sample file is missing columns: {missing}")
