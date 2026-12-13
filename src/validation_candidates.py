"""Pick the peptides a prospective test needs, spanning the predicted range.

    python validation_candidates.py

Writes results/validation_candidates.csv.
"""

import os

import pandas as pd

from config import RESULTS_DIR, VALID_PATHOGENS

SYNTHESISED = {"CKRAKTIAIAKVLKLVPRKKC", "DEGKTIAIGKVLKLVPEKD"}
SOURCES = ["design_candidates.csv", "design_candidates_sst01_rules.csv"]
TARGETS = [("predicted active, strongest", "max"),
           ("predicted active, mid range", 0.65),
           ("borderline, near the 0.5 cut-off", 0.45),
           ("predicted inactive, negative control", "min")]


def pool():
    frames = []
    for name in SOURCES:
        path = os.path.join(RESULTS_DIR, name)
        if os.path.exists(path):
            frame = pd.read_csv(path)
            frame["source"] = name
            frames.append(frame)
    if not frames:
        raise SystemExit("No design candidates found; run design_peptides.py")

    table = pd.concat(frames, ignore_index=True)
    table = table[table["passes_filters"]]
    table = table[~table["variant"].isin(SYNTHESISED)]
    table = table.drop_duplicates(subset="variant")
    columns = [f"RF_{p}" for p in VALID_PATHOGENS]
    table["passes_all_three"] = (table[columns] > 0.5).all(axis=1)
    return table.sort_values("RF_mean", ascending=False).reset_index(drop=True)


def main():
    table = pool()
    print(f"{len(table)} distinct scored variants, "
          f"mean RF probability {table['RF_mean'].min():.3f} to "
          f"{table['RF_mean'].max():.3f}\n")

    picked, taken = [], set()
    for role, target in TARGETS:
        free = table[~table["variant"].isin(taken)]
        if target == "max":
            row = free.iloc[0]
        elif target == "min":
            row = free.iloc[-1]
        else:
            row = free.loc[(free["RF_mean"] - target).abs().idxmin()]
        taken.add(row["variant"])
        picked.append({
            "role": role,
            "sequence": row["variant"],
            "length": len(row["variant"]),
            "parent_template": row["template"],
            "RF_mean": round(row["RF_mean"], 3),
            **{f"RF_{p}": round(row[f"RF_{p}"], 3) for p in VALID_PATHOGENS},
            "passes_all_three": bool(row["passes_all_three"]),
            "passes_synthesis_filters": bool(row["passes_filters"]),
            "source": row["source"],
        })

    out = pd.DataFrame(picked)
    out.to_csv(os.path.join(RESULTS_DIR, "validation_candidates.csv"),
               index=False)
    print(out.to_string(index=False))
    print("\nTesting these alongside SST-01 gives the prospective arm a "
          "false-positive rate and a negative control, which one peptide "
          "cannot.")
    print(f"written to {RESULTS_DIR}/validation_candidates.csv")


if __name__ == "__main__":
    main()
