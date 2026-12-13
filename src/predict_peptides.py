"""Score the parent peptide and SST-01 with the models trained on the
identity-disjoint split. Writes results/predictions_corrected.csv.
"""
import joblib, pandas as pd
from config import MODEL_DIR, MODEL_LIST, RESULTS_DIR, VALID_PATHOGENS
from features import build_feature_table

PEPTIDES = {"parent (DEGKTIAIGKVLKLVPEKD)": "DEGKTIAIGKVLKLVPEKD",
            "SST-01 (CKRAKTIAIAKVLKLVPRKKC)": "CKRAKTIAIAKVLKLVPRKKC"}
X = build_feature_table(list(PEPTIDES.values()))
rows = []
for mdl in MODEL_LIST:
    for pat in VALID_PATHOGENS:
        try:
            m = joblib.load(f"{MODEL_DIR}/{pat}/{mdl}.joblib")
        except FileNotFoundError:
            continue
        p = m.predict_proba(X)[:, 1]
        for (name, _), prob in zip(PEPTIDES.items(), p):
            rows.append({"peptide": name, "model": mdl, "pathogen": pat,
                         "p_active": round(float(prob), 3)})
out = pd.DataFrame(rows)
out.to_csv(f"{RESULTS_DIR}/predictions_corrected.csv", index=False)
print(out.pivot_table(index=["model", "peptide"], columns="pathogen",
                      values="p_active").round(3).to_string())
print(f"\nwritten to {RESULTS_DIR}/predictions_corrected.csv")

DESCRIPTORS = ["Length", "Charge", "Isoelectric_Point", "Hydrophobicity",
               "Flexibility", "Hydrophobicity_Eisenberg", "Flexibility_Vihinen"]
table = X[DESCRIPTORS].copy()
table.insert(0, "peptide", list(PEPTIDES))
table.loc["change"] = ["SST-01 - parent"] + list(
    X[DESCRIPTORS].iloc[1] - X[DESCRIPTORS].iloc[0])
table[DESCRIPTORS] = table[DESCRIPTORS].astype(float).round(2)
table.to_csv(f"{RESULTS_DIR}/descriptors_parent_vs_sst01.csv", index=False)
print("\n" + table.to_string(index=False))
print(f"\nwritten to {RESULTS_DIR}/descriptors_parent_vs_sst01.csv")
