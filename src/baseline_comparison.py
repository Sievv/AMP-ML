"""Rule-based baselines, for comparison against the trained models.

    python baseline_comparison.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             f1_score, matthews_corrcoef)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import VALID_PATHOGENS, RESULTS_DIR, RANDOM_STATE
from prepare_data import load_processed_data


def threshold_at_prevalence(train_scores, train_labels, test_scores):
    cut = np.percentile(train_scores, 100 * (1 - train_labels.mean()))
    return (test_scores > cut).astype(int)


def main():
    rows = []
    for pathogen in VALID_PATHOGENS:
        X_train, X_test, y_train, y_test = load_processed_data(pathogen)
        y_train = np.asarray(y_train).ravel()
        y_test = np.asarray(y_test).ravel()

        for label, column in (("net charge alone", "Charge"),
                              ("isoelectric point alone", "Isoelectric_Point")):
            score = X_test[column].values
            pred = threshold_at_prevalence(X_train[column].values, y_train, score)
            rows.append({
                "pathogen": pathogen, "baseline": label,
                "auprc": average_precision_score(y_test, score),
                "auroc": roc_auc_score(y_test, score),
                "f1": f1_score(y_test, pred, zero_division=0),
                "mcc": matthews_corrcoef(y_test, pred),
            })

        columns = ["Charge", "Isoelectric_Point"]
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000,
                                       random_state=RANDOM_STATE)),
        ])
        model.fit(X_train[columns], y_train)
        prob = model.predict_proba(X_test[columns])[:, 1]
        pred = model.predict(X_test[columns])
        rows.append({
            "pathogen": pathogen, "baseline": "logistic: charge + pI",
            "auprc": average_precision_score(y_test, prob),
            "auroc": roc_auc_score(y_test, prob),
            "f1": f1_score(y_test, pred, zero_division=0),
            "mcc": matthews_corrcoef(y_test, pred),
        })

    out = pd.DataFrame(rows)
    path = f"{RESULTS_DIR}/baseline_comparison.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
