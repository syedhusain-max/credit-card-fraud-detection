"""Shared data preparation and the NumPy autoencoder used by both training and the app.

The dataset's V1–V28 columns are anonymised PCA components, published that way by the bank
to protect cardholder privacy. 'Time' is seconds since the first transaction and 'Amount'
is the transaction value.
"""

import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *V_COLS, "Amount"]
FEATURES = [*V_COLS, "log_amount", "hour"]
LABEL = "Class"


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}"
        )
    out = df[V_COLS].apply(pd.to_numeric, errors="raise").astype("float32")
    out["log_amount"] = np.log1p(
        pd.to_numeric(df["Amount"], errors="raise").clip(lower=0)
    ).astype("float32")
    out["hour"] = ((pd.to_numeric(df["Time"], errors="raise") / 3600) % 24).astype(
        "float32"
    )
    return out[FEATURES]


class NumpyAutoencoder:
    """Forward pass of the trained Keras autoencoder in plain NumPy, so the web app
    doesn't need TensorFlow. Training checks it matches Keras exactly."""

    def __init__(self, path):
        data = np.load(path)
        self.mean, self.std = data["mean"], data["std"]
        n = int(data["n_layers"])
        self.layers = [
            (data[f"W{i}"], data[f"b{i}"], str(data[f"act{i}"])) for i in range(n)
        ]

    def scale(self, X):
        return (np.asarray(X, dtype="float32") - self.mean) / self.std

    def reconstruct(self, Z):
        h = Z
        for W, b, act in self.layers:
            h = h @ W + b
            if act == "relu":
                h = np.maximum(h, 0)
        return h

    def error(self, X):
        """Reconstruction error per row: high = unusual compared with normal transactions."""
        Z = self.scale(X)
        return np.mean((self.reconstruct(Z) - Z) ** 2, axis=1)
