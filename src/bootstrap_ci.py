"""Bootstrap 95% confidence intervals on the held-out test set, for every
tuned model and every pathogen.

    python bootstrap_ci.py

Writes results/metrics_tuned_with_CI.csv.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

from config import MODEL_DIR, MODEL_LIST, PROCESSED_DIR, RESULTS_DIR, VALID_PATHOGENS

B = 2000
SEED = 42


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for pathogen in VALID_PATHOGENS:
        X = pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/X_test.csv")
        y = pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/y_test.csv").iloc[:, 0].values
        for name in MODEL_LIST:
            try:
                model = joblib.load(f"{MODEL_DIR}/{pathogen}/{name}.joblib")
            except FileNotFoundError:
                continue
            prob = model.predict_proba(X)[:, 1]
            pred = (prob >= 0.5).astype(int)

            draws = {"auprc": [], "auroc": [], "f1": [], "mcc": []}
            for _ in range(B):
                i = rng.integers(0, len(y), len(y))
                if len(np.unique(y[i])) < 2:
                    continue
                draws["auprc"].append(average_precision_score(y[i], prob[i]))
                draws["auroc"].append(roc_auc_score(y[i], prob[i]))
                draws["f1"].append(f1_score(y[i], pred[i], zero_division=0))
                draws["mcc"].append(matthews_corrcoef(y[i], pred[i]))

            row = {"pathogen": pathogen, "model": name,
                   "auprc": round(average_precision_score(y, prob), 3),
                   "auroc": round(roc_auc_score(y, prob), 3),
                   "f1": round(f1_score(y, pred, zero_division=0), 3),
                   "mcc": round(matthews_corrcoef(y, pred), 3)}
            for metric, values in draws.items():
                lo, hi = np.percentile(values, [2.5, 97.5])
                row[f"{metric}_ci"] = f"[{lo:.3f}-{hi:.3f}]"
            rows.append(row)

    out = pd.DataFrame(rows)
    path = f"{RESULTS_DIR}/metrics_tuned_with_CI.csv"
    out.to_csv(path, index=False)
    print(out[["pathogen", "model", "auprc", "auprc_ci", "mcc", "mcc_ci"]]
          .to_string(index=False))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
