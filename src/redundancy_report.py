"""Count the redundancy between the source databases the peptides came from.

    python redundancy_report.py

Writes results/source_redundancy.csv and results/source_overlap.csv.
"""

import os
import re
from collections import Counter

import pandas as pd

from config import RESULTS_DIR, WORKBOOK
from xlsx import table

SHEETS = {"klebsiella": "KP active", "ecoli": "EC active",
          "pseudomonas": "PS active"}
INACTIVE = "Inactive (shared)"


def databases(field):
    field = re.sub(r"\s+via\s+GRAMPA\s*$", "", field.strip())
    names = []
    for part in field.split(";"):
        part = part.strip()
        if not part or re.fullmatch(r"AP\d+", part):
            continue
        names.append(part.split()[0].replace("APD3", "APD"))
    return sorted(set(names))


def main():
    source = pd.DataFrame(table(WORKBOOK, "Source"))
    source["db_list"] = source["Source_database"].map(databases)
    source["n_databases"] = source["db_list"].map(len)

    holdings = Counter(d for names in source["db_list"] for d in names)
    rows = [{"database": name, "records": count,
             "percent_of_305_actives": round(count / len(source) * 100, 1)}
            for name, count in holdings.most_common()]
    rows.append({"database": "in more than one database",
                 "records": int((source["n_databases"] > 1).sum()),
                 "percent_of_305_actives": round(
                     float((source["n_databases"] > 1).mean()) * 100, 1)})
    redundancy = pd.DataFrame(rows)

    sequences = {name: {r["Sequence"] for r in table(WORKBOOK, sheet)}
                 for name, sheet in SHEETS.items()}
    inactive = {r["Sequence"] for r in table(WORKBOOK, INACTIVE)}
    active_all = set().union(*sequences.values())

    overlap = []
    names = list(SHEETS)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = sequences[first] & sequences[second]
            overlap.append({"set_a": first, "set_b": second,
                            "n_a": len(sequences[first]),
                            "n_b": len(sequences[second]),
                            "shared_sequences": len(shared)})
    overlap.append({"set_a": "all three actives", "set_b": "intersection",
                    "n_a": len(active_all), "n_b": len(active_all),
                    "shared_sequences": len(
                        sequences["klebsiella"] & sequences["ecoli"]
                        & sequences["pseudomonas"])})
    overlap.append({"set_a": "actives", "set_b": "inactive pool",
                    "n_a": len(active_all), "n_b": len(inactive),
                    "shared_sequences": len(active_all & inactive)})
    overlap = pd.DataFrame(overlap)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    redundancy.to_csv(os.path.join(RESULTS_DIR, "source_redundancy.csv"),
                      index=False)
    overlap.to_csv(os.path.join(RESULTS_DIR, "source_overlap.csv"),
                   index=False)

    print("database holdings over the 305 active records:")
    print(redundancy.to_string(index=False))
    print("\nsequences held in common:")
    print(overlap.to_string(index=False))

    contradictions = len(active_all & inactive)
    if contradictions:
        print(f"\n{contradictions} sequence(s) labelled both active and "
              "inactive - these must be resolved before training.")
    else:
        print("\nNo sequence is labelled both active and inactive.")
    print(f"written to {RESULTS_DIR}/source_redundancy.csv "
          f"and source_overlap.csv")


if __name__ == "__main__":
    main()
