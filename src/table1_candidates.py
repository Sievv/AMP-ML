"""Re-score the five tabulated design candidates with the deposited models.

    python table1_candidates.py

The probabilities printed in the submitted Table 1 came from models
trained on the pre-clustering split. Those models no longer exist. This
script re-scores every parent and modified sequence in Table 1 with the
random forests trained on the identity-disjoint split, and applies the
stated screening filters, so that any candidate failing a criterion is
recorded rather than left implicit.

Writes results/table1_candidates.csv and results/table1_filters.csv.
"""

import joblib
import pandas as pd

from config import MODEL_DIR, RESULTS_DIR, VALID_PATHOGENS
from features import build_feature_table

PAIRS = [
    ("P1", "DEGKTIAIGKVLKLVPEKD", "CKRAKTIAIAKVLKLVPRKKC", "SST-01"),
    ("P2", "GKYGFYTHVFRLKKWIQKVIDRLGS",
     "CAKYAFYTHVFRLKKWIQKVIKRLGAC", ""),
    ("P3", "MKPRLCFNFRRRSISPCYISISYLLVAKLFKLFKIH",
     "MKARLCFNFRRRAIACYISISYLLVAKLFKLFK", ""),
    ("P4", "AKKCRKFLN", "CAKKCRKFLNC", ""),
    ("P5", "PILIGVGIVLLVILIFKIVSWIPTKKKNQ",
     "CAILIAVAVILLVILIFKIVSWIPTKKKNQC", ""),
]

SHORT = {"klebsiella": "KP", "ecoli": "EC", "pseudomonas": "PS"}

LENGTH_RANGE = (5, 50)
CHARGE_RANGE = (2, 9)
HYDROPHOBIC_RANGE = (0.30, 0.50)
PI_MINIMUM = 9.0
PROLINE_MAXIMUM = 1
PROBABILITY_MINIMUM = 0.5


def forests():
    loaded = {}
    for pathogen in VALID_PATHOGENS:
        loaded[pathogen] = joblib.load(
            f"{MODEL_DIR}/{pathogen}/random_forest.joblib")
    return loaded


def score(sequences, models):
    table = build_feature_table(sequences)
    out = {}
    for pathogen, model in models.items():
        out[pathogen] = model.predict_proba(table)[:, 1]
    return table, out


def hydrophobic_fraction(row):
    """Hydrophobicity is a residue count, so the stated 30-50% filter
    applies to it only after division by the sequence length."""
    return float(row.Hydrophobicity) / float(row.Length)


def filters(row, sequence, probabilities):
    checks = {
        "length 5-50": LENGTH_RANGE[0] <= row.Length <= LENGTH_RANGE[1],
        "charge +2 to +9": CHARGE_RANGE[0] <= row.Charge <= CHARGE_RANGE[1],
        "hydrophobic fraction 0.30-0.50":
            HYDROPHOBIC_RANGE[0] <= hydrophobic_fraction(row)
            <= HYDROPHOBIC_RANGE[1],
        "pI above 9": row.Isoelectric_Point > PI_MINIMUM,
        "at most one proline": sequence.count("P") <= PROLINE_MAXIMUM,
        "probability above 0.5 for all three":
            all(p > PROBABILITY_MINIMUM for p in probabilities),
    }
    return checks


def main():
    models = forests()
    parents = [parent for _, parent, _, _ in PAIRS]
    modified = [variant for _, _, variant, _ in PAIRS]

    _, parent_probability = score(parents, models)
    features, variant_probability = score(modified, models)

    rows = []
    filter_rows = []
    for index, (tag, parent, variant, alias) in enumerate(PAIRS):
        before = [parent_probability[p][index] for p in VALID_PATHOGENS]
        after = [variant_probability[p][index] for p in VALID_PATHOGENS]
        label = f"{variant} ({alias})" if alias else variant
        rows.append({
            "No": tag,
            "Parent sequence": parent,
            "Modified sequence": label,
            "Parent probability (KP / EC / PS)":
                " / ".join(f"{p:.2f}" for p in before),
            "Modified probability (KP / EC / PS)":
                " / ".join(f"{p:.2f}" for p in after),
        })
        checks = filters(features.iloc[index], variant, after)
        failed = [name for name, ok in checks.items() if not ok]
        filter_rows.append({
            "No": tag,
            "Length": int(features.iloc[index].Length),
            "Net charge": int(features.iloc[index].Charge),
            "Hydrophobic fraction":
                round(hydrophobic_fraction(features.iloc[index]), 3),
            "Isoelectric point":
                round(float(features.iloc[index].Isoelectric_Point), 2),
            "Proline count": variant.count("P"),
            "Lowest probability": round(float(min(after)), 2),
            "Passes every filter": "yes" if not failed else "no",
            "Filters failed": "; ".join(failed) if failed else "none",
        })

    candidates = pd.DataFrame(rows)
    checks_table = pd.DataFrame(filter_rows)
    candidates.to_csv(f"{RESULTS_DIR}/table1_candidates.csv", index=False)
    checks_table.to_csv(f"{RESULTS_DIR}/table1_filters.csv", index=False)

    print(candidates.to_string(index=False))
    print()
    print(checks_table.to_string(index=False))
    passing = checks_table.loc[
        checks_table["Passes every filter"] == "yes", "No"].tolist()
    print(f"\npassing every stated filter: "
          f"{', '.join(passing) if passing else 'none'}")
    print(f"\nwritten to {RESULTS_DIR}/table1_candidates.csv and "
          f"{RESULTS_DIR}/table1_filters.csv")


if __name__ == "__main__":
    main()
