"""Fixed UCI 350 experiment. Never select cutoffs on benchmark labels."""
import sys

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, brier_score_loss, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark_credit import load, reliance


def choose(y, probabilities):
    # Highest cutoff wins equal F2 scores.
    return max(range(1, 100), key=lambda i: (
        fbeta_score(y, probabilities >= i / 100, beta=2, zero_division=0), i)) / 100


def partition(y):
    dev, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    fit, validation = train_test_split(dev, test_size=.2, random_state=73,
                                       stratify=np.asarray(y)[dev])
    return fit, validation, test


def report(y, p, cutoff):
    precision, recall, _ = precision_recall_curve(y, p)
    return (precision_score(y, p >= cutoff, zero_division=0), recall_score(y, p >= cutoff),
            auc(recall, precision), roc_auc_score(y, p), brier_score_loss(y, p))


def experiment(x, y):
    fit, validation, test = partition(y)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    tree = HistGradientBoostingClassifier(max_iter=80, early_stopping=False, random_state=42)
    models = {'logistic': logistic, 'boost': tree,
              **{method: CalibratedClassifierCV(tree, method=method, cv=3)
                 for method in ('sigmoid', 'isotonic')}}
    frozen = {}
    for name, model in models.items():
        model.fit(x.iloc[fit], y.iloc[fit])
        probs = model.predict_proba(x.iloc[validation])[:, 1]
        frozen[name] = choose(y.iloc[validation], probs)

    print('model cutoff precision recall PR-AUC ROC-AUC Brier')
    for name, model in models.items():
        p = model.predict_proba(x.iloc[test])[:, 1]
        for cutoff in (.5, frozen[name]):
            scores = report(y.iloc[test], p, cutoff)
            print(name, cutoff, *(f'{v:.4f}' for v in scores))
    print(reliance(models['isotonic'], x.iloc[test], y.iloc[test], brier_score_loss(y.iloc[test],
                   models['isotonic'].predict_proba(x.iloc[test])[:, 1])))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        experiment(*load(sys.argv[1]))
