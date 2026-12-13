"""Test what the classifiers actually separate.

    python confound_check.py

Writes results/confound_check.csv.
"""

import os
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import (MODEL_DIR, PROCESSED_DIR, RESULTS_DIR, SEQUENCE_COLUMN,
                    VALID_PATHOGENS)
from features import FEATURE_ORDER, build_feature_table

SEED = 42


def model_for(pathogen):
    return joblib.load(os.path.join(MODEL_DIR, pathogen,
                                    "random_forest.joblib"))


def order_invariance(pathogen, rng):
    split = pd.read_csv(os.path.join(PROCESSED_DIR, pathogen,
                                     "split_assignment.csv"))
    test = split[split.split == "test"][SEQUENCE_COLUMN].tolist()
    shuffled = ["".join(rng.sample(list(s), len(s))) for s in test]

    model = model_for(pathogen)
    original = model.predict_proba(build_feature_table(test))[:, 1]
    scrambled = model.predict_proba(build_feature_table(shuffled))[:, 1]
    difference = np.abs(original - scrambled)
    return {"pathogen": pathogen, "n_test": len(test),
            "max_probability_shift_when_shuffled": round(
                float(difference.max()), 6),
            "mean_probability_shift_when_shuffled": round(
                float(difference.mean()), 6)}


def single_descriptor_auroc(pathogen):
    X = pd.read_csv(os.path.join(PROCESSED_DIR, pathogen, "X_test.csv"))
    y = pd.read_csv(os.path.join(PROCESSED_DIR, pathogen,
                                 "y_test.csv")).squeeze("columns")
    rows = []
    for column in FEATURE_ORDER:
        if column not in X.columns or X[column].nunique() < 2:
            continue
        auroc = roc_auc_score(y, X[column])
        rows.append({"pathogen": pathogen, "descriptor": column,
                     "auroc_alone": round(max(auroc, 1 - auroc), 3)})
    return rows


def main():
    rng = random.Random(SEED)

    invariance = pd.DataFrame([order_invariance(p, rng)
                               for p in VALID_PATHOGENS])
    print("shuffling every test peptide, keeping its composition:")
    print(invariance.to_string(index=False))
    shift = float(invariance["max_probability_shift_when_shuffled"].max())
    print(f"\nThe largest shift over all {int(invariance.n_test.sum())} test "
          f"peptides is {shift:.3f}. The only order-sensitive descriptor is "
          "isoelectric point, through the two terminal residues; every other "
          "descriptor is a length, a count, a fraction, a mean over residues "
          "or an amino acid frequency. The models therefore score a peptide "
          "and an anagram of it alike, and nothing they report supports a "
          "claim about sequence arrangement, amphipathicity or helical face.")

    alone = pd.DataFrame([r for p in VALID_PATHOGENS
                          for r in single_descriptor_auroc(p)])
    best = (alone.sort_values("auroc_alone", ascending=False)
            .groupby("pathogen").head(5))
    print("\nstrongest single descriptors, held-out test set:")
    print(best.to_string(index=False))

    out = pd.concat([
        invariance.assign(check="order invariance"),
        alone.assign(check="single descriptor AUROC"),
    ], ignore_index=True)
    out.to_csv(os.path.join(RESULTS_DIR, "confound_check.csv"), index=False)
    print(f"\nwritten to {RESULTS_DIR}/confound_check.csv")
    print("Read with baseline_comparison.csv: a single composition "
          "descriptor approaching the full model means the classifier "
          "is largely a charge detector, and this feature set cannot "
          "rule that out.")


if __name__ == "__main__":
    main()
