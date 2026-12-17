"""Train a credit-card fraud detector on creditcard.csv (284,807 transactions, 0.17% fraud).

Three approaches, compared on the same later-in-time test set:
  1. Autoencoder (deep learning, unsupervised): learns what NORMAL transactions look like;
     a high reconstruction error means "unusual".
  2. XGBoost (supervised): learns from labelled fraud examples.
  3. Hybrid: XGBoost that also gets the autoencoder's error as an extra signal (served in the app).

Writes:
  models/   xgb_hybrid.json, autoencoder.npz, model_info.json, test_scores.npz  -> used by the app
  outputs/  charts, metrics.json, RESULTS.md                                    -> for the README
  data/sample_transactions.csv                                                  -> demo transactions

Example:
    python src/train.py --data data/creditcard.csv
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from features import (
    FEATURES,
    LABEL,
    RAW_COLUMNS,
    NumpyAutoencoder,
    to_features,
)


def best_f1_threshold(y_true, score):
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, score, threshold, amount):
    pred = score >= threshold
    fraud = y == 1
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
        "frauds_caught": int((pred & fraud).sum()),
        "frauds_total": int(fraud.sum()),
        "false_alarms": int((pred & ~fraud).sum()),
        "fraud_amount_caught_pct": float(
            amount[pred & fraud].sum() / max(amount[fraud].sum(), 1e-9)
        ),
        "false_alarms_per_10k": float(
            (pred & ~fraud).sum() / max((~fraud).sum(), 1) * 10_000
        ),
    }


def train_autoencoder(Z_train_normal, Z_val_normal, epochs, seed):
    import keras
    import tensorflow as tf
    from keras import layers

    tf.random.set_seed(seed)
    n = Z_train_normal.shape[1]
    model = keras.Sequential(
        [
            keras.Input(shape=(n,)),
            layers.Dense(20, activation="relu"),
            layers.Dense(
                8, activation="relu"
            ),  # bottleneck: forces it to learn the normal pattern
            layers.Dense(20, activation="relu"),
            layers.Dense(n, activation="linear"),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    model.fit(
        Z_train_normal,
        Z_train_normal,
        validation_data=(Z_val_normal, Z_val_normal),
        epochs=epochs,
        batch_size=256,
        callbacks=[stop],
        verbose=2,
    )
    return model


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True, help="Path to creditcard.csv")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--sample-path", default="data/sample_transactions.csv")
    ap.add_argument("--ae-epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    models_dir, out_dir = Path(args.models_dir), Path(args.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    if LABEL not in df.columns:
        raise SystemExit(f"Column '{LABEL}' not found. Is this creditcard.csv?")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    X = to_features(df).to_numpy()
    y = df[LABEL].astype(int).to_numpy()
    amount = df["Amount"].to_numpy(dtype=float)
    print(f"{len(df):,} transactions | fraud rate {y.mean():.3%}")

    # Time-based split: train on the past, test on the future (like real life). 60/20/20.
    n = len(df)
    tr, va, te = (
        slice(0, int(n * 0.6)),
        slice(int(n * 0.6), int(n * 0.8)),
        slice(int(n * 0.8), n),
    )
    print(f"frauds: train {y[tr].sum()} | val {y[va].sum()} | test {y[te].sum()}")

    # ---- 1. Autoencoder, trained ONLY on normal transactions
    normal_tr = X[tr][y[tr] == 0]
    mean, std = normal_tr.mean(0), normal_tr.std(0) + 1e-6
    ae = train_autoencoder(
        (normal_tr - mean) / std,
        (X[va][y[va] == 0] - mean) / std,
        args.ae_epochs,
        args.seed,
    )

    weights = {
        "mean": mean.astype("float32"),
        "std": std.astype("float32"),
        "n_layers": len(ae.layers),
    }
    for i, layer in enumerate(ae.layers):
        W, b = layer.get_weights()
        weights.update({f"W{i}": W, f"b{i}": b, f"act{i}": layer.activation.__name__})
    np.savez(models_dir / "autoencoder.npz", **weights)

    np_ae = NumpyAutoencoder(models_dir / "autoencoder.npz")
    check = (X[te][:500] - mean) / std
    keras_err = np.mean((ae.predict(check, verbose=0) - check) ** 2, axis=1)
    assert np.allclose(np_ae.error(X[te][:500]), keras_err, rtol=1e-3, atol=1e-5), (
        "NumPy AE != Keras AE"
    )
    ae_err = np_ae.error(X)

    # ---- 2. XGBoost on the original features, and 3. hybrid with the autoencoder error added
    def fit_xgb(features):
        clf = xgb.XGBClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            scale_pos_weight=float(np.sqrt((y[tr] == 0).sum() / max(1, y[tr].sum()))),
            eval_metric="aucpr",
            early_stopping_rounds=100,
            random_state=args.seed,
            tree_method="hist",
        )
        clf.fit(features[tr], y[tr], eval_set=[(features[va], y[va])], verbose=False)
        return clf.get_booster()[: clf.best_iteration + 1]

    X_hybrid = np.column_stack([X, ae_err])
    hybrid_names = [*FEATURES, "ae_error"]
    xgb_plain = fit_xgb(X)
    xgb_hybrid = fit_xgb(X_hybrid)
    xgb_hybrid.feature_names = hybrid_names

    def hybrid_prob(rows):
        return xgb_hybrid.predict(
            xgb.DMatrix(X_hybrid[rows], feature_names=hybrid_names)
        )

    scores = {
        "Autoencoder (unsupervised)": ae_err,
        "XGBoost": xgb_plain.predict(xgb.DMatrix(X)),
        "Hybrid: XGBoost + autoencoder": hybrid_prob(slice(None)),
    }

    results = {}
    for name, s in scores.items():
        threshold = best_f1_threshold(y[va], s[va])
        results[name] = evaluate(y[te], s[te], threshold, amount[te])
        r = results[name]
        print(
            f"{name:32s} PR-AUC {r['pr_auc']:.3f} | recall {r['recall']:.2%} | precision {r['precision']:.2%}"
        )

    hyb = results["Hybrid: XGBoost + autoencoder"]

    # ---- save what the app needs
    xgb_hybrid.save_model(str(models_dir / "xgb_hybrid.json"))
    normal_val_err = np.sort(ae_err[va][y[va] == 0])
    info = {
        "features": hybrid_names,
        "threshold": hyb["threshold"],
        "ae_error_percentiles": {
            str(p): float(np.percentile(normal_val_err, p)) for p in (50, 90, 99, 99.9)
        },
        "ae_mean_error_train_normal": float(ae_err[tr][y[tr] == 0].mean()),
        "ae_mean_error_val_normal": float(normal_val_err.mean()),
        "test_metrics": hyb,
        "xgboost_version": xgb.__version__,
    }
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    np.savez_compressed(
        models_dir / "test_scores.npz",
        y=y[te].astype("int8"),
        amount=amount[te].astype("float32"),
        prob=scores["Hybrid: XGBoost + autoencoder"][te].astype("float32"),
    )

    # Demo transactions: every test fraud + 400 random normal test transactions.
    test_df = df.iloc[te]
    rng = np.random.default_rng(args.seed)
    normal_idx = test_df.index[test_df[LABEL] == 0]
    pick = np.concatenate(
        [
            test_df.index[test_df[LABEL] == 1],
            rng.choice(normal_idx, size=min(400, len(normal_idx)), replace=False),
        ]
    )
    sample_path = Path(args.sample_path)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[np.sort(pick), [*RAW_COLUMNS, LABEL]].round(6).to_csv(
        sample_path, index=False
    )

    # ---- charts
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y[te], s[te])
        ax.plot(r, p, label=f"{name} (AP {results[name]['pr_auc']:.3f})")
    ax.axhline(y[te].mean(), color="k", ls="--", lw=0.8, label="random guess")
    ax.set(
        title="Precision-recall on future transactions (test)",
        xlabel="Recall (fraud caught)",
        ylabel="Precision (alerts that are real fraud)",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.logspace(
        np.log10(max(ae_err[te].min(), 1e-4)), np.log10(ae_err[te].max()), 60
    )
    ax.hist(ae_err[te][y[te] == 0], bins=bins, alpha=0.6, density=True, label="normal")
    ax.hist(ae_err[te][y[te] == 1], bins=bins, alpha=0.6, density=True, label="fraud")
    ax.set_xscale("log")
    ax.set(
        title="Autoencoder reconstruction error (test)",
        xlabel="error (log scale)",
        ylabel="density",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "autoencoder_error.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y[te],
        (scores["Hybrid: XGBoost + autoencoder"][te] >= hyb["threshold"]).astype(int),
        display_labels=["Normal", "Fraud"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
        values_format=",d",
    )
    ax.set_title("Hybrid model on test set")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # ---- numbers
    metrics = {
        "models": results,
        "n_train": tr.stop,
        "n_val": va.stop - va.start,
        "n_test": n - te.start,
        "ae_mean_error_train_normal": info["ae_mean_error_train_normal"],
        "ae_mean_error_val_normal": info["ae_mean_error_val_normal"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lines = [
        "| Model | PR-AUC | ROC-AUC | Precision | Recall | Fraud caught | False alarms / 10k |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['precision']:.1%} | {r['recall']:.1%} "
            f"| {r['frauds_caught']}/{r['frauds_total']} | {r['false_alarms_per_10k']:.1f} |"
        )
    lines += [
        "",
        f"Test set: the last 20% of transactions in time ({n - te.start:,} transactions, {hyb['frauds_total']} frauds).",
        (
            f"Hybrid model: catches **{hyb['recall']:.0%}** of frauds and **{hyb['fraud_amount_caught_pct']:.0%}** "
            f"of the fraud money, with **{hyb['false_alarms_per_10k']:.1f}** false alarms per 10,000 normal transactions."
        ),
    ]
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
