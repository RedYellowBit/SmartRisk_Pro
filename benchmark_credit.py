"""Frozen UCI 350 evaluation. No application model or raw data is persisted."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, recall_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
FEATURES = ["LIMIT_BAL", "PAY_0", *[f"PAY_{i}" for i in range(2, 7)],
            *[f"{p}{i}" for p in ("BILL_AMT", "PAY_AMT") for i in range(1, 7)]]
TARGET = "default payment next month"


def load(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected UCI archive revision")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        df = pd.read_excel(io.BytesIO(archive.read("default of credit card clients.xls")), header=1)
    if len(df) != 30000 or not df.ID.is_unique or set(df[TARGET]) != {0, 1}:
        raise ValueError("Unexpected cohort")
    return df[FEATURES], df[TARGET]


def metrics(y, p):
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid predicted probabilities")
    bins = np.minimum((p * 10).astype(int), 9)
    residual = np.bincount(bins, weights=p - np.asarray(y))
    return dict(accuracy=accuracy_score(y, p >= .5), auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p), recall=recall_score(y, p >= .5),
                brier=brier_score_loss(y, p), ece10=abs(residual).sum() / len(y))


def paired_brier(y, baseline, candidate, repeats=1000):
    """Resample the same holdout rows for both fitted models."""
    delta = (candidate - y) ** 2 - (baseline - y) ** 2
    rng = np.random.default_rng(42)
    means = [rng.choice(delta, len(delta)).mean() for _ in range(repeats)]
    return dict(difference=float(delta.mean()), interval95=np.quantile(means, [.025, .975]).tolist())


def reliance(model, test, held, base_loss):
    """Shuffle months together within each group to retain their internal ordering."""
    groups = {"credit_limit": FEATURES[:1], "repayment_status": FEATURES[1:7],
              "bills": FEATURES[7:13], "payments": FEATURES[13:]}
    changes = {name: [] for name in groups}
    rng = np.random.default_rng(42)
    for _ in range(10):
        rows = rng.permutation(len(test))
        for name, columns in groups.items():
            shuffled = test.copy()
            shuffled[columns] = test.iloc[rows][columns].to_numpy()
            p = model.predict_proba(shuffled)[:, 1]
            changes[name].append(brier_score_loss(held, p) - base_loss)
    return {name: float(np.mean(values)) for name, values in changes.items()}


def evaluate(X, y):
    train, test, labels, held = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    models = {"prior": DummyClassifier(strategy="prior"), "logistic": logistic,
              "isotonic": CalibratedClassifierCV(logistic, method="isotonic", cv=3)}
    predictions = {name: model.fit(train, labels).predict_proba(test)[:, 1]
                   for name, model in models.items()}
    result = {name: metrics(held, p) for name, p in predictions.items()}
    result["isotonic_minus_logistic_brier"] = paired_brier(
        np.asarray(held), predictions["logistic"], predictions["isotonic"])
    result["isotonic_permutation_brier_increase"] = reliance(
        models["isotonic"], test, held, result["isotonic"]["brier"])
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(*load(sys.argv[1])), indent=2))
