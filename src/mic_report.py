"""Report the MIC data behind the active sets, and where each value came from.

    python mic_report.py

Writes results/mic_summary.csv, mic_by_source.csv and mic_values.csv.
"""

import os

import numpy as np
import pandas as pd

from config import RAW_DIR, RESULTS_DIR, VALID_PATHOGENS

THRESHOLD = 25.0


def load(pathogen):
    mic = pd.read_csv(os.path.join(RAW_DIR, pathogen, "mic.csv"))
    mic["MIC_ugml"] = pd.to_numeric(mic["MIC_ugml"], errors="coerce")
    mic["pathogen"] = pathogen
    return mic


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    everything = pd.concat([load(p) for p in VALID_PATHOGENS],
                           ignore_index=True)

    rows = []
    for pathogen, group in everything.groupby("pathogen", sort=False):
        mic = group["MIC_ugml"].dropna()
        rows.append({
            "pathogen": pathogen,
            "n_active": len(group),
            "n_with_mic": len(mic),
            "min": round(mic.min(), 3),
            "q1": round(mic.quantile(0.25), 3),
            "median": round(mic.median(), 3),
            "q3": round(mic.quantile(0.75), 3),
            "max": round(mic.max(), 3),
            "n_at_or_below_1": int((mic <= 1).sum()),
            "n_at_or_below_10": int((mic <= 10).sum()),
            f"n_above_{THRESHOLD:g}": int((mic > THRESHOLD).sum()),
            "n_reported_in_molar": int(
                group["Value_as_reported"].fillna("").str.contains("M").sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS_DIR, "mic_summary.csv"), index=False)
    print(summary.to_string(index=False))

    by_source = (everything
                 .assign(database=everything["Source_database"].fillna(""),
                         evidence=everything["Evidence_status"].fillna(""),
                         tier=everything["PMID_verification_tier"]
                         .fillna("unflagged").replace("", "unflagged"))
                 .groupby(["pathogen", "evidence", "tier"], dropna=False)
                 .agg(n=("ID", "size"),
                      median_mic=("MIC_ugml", lambda v: round(v.median(), 3)))
                 .reset_index())
    by_source.to_csv(os.path.join(RESULTS_DIR, "mic_by_source.csv"),
                     index=False)

    media = (everything["Medium"].fillna("not stated")
             .replace("", "not stated").value_counts())
    print("\nassay medium:")
    print(media.to_string())

    everything.to_csv(os.path.join(RESULTS_DIR, "mic_values.csv"), index=False)

    above = everything[everything["MIC_ugml"] > THRESHOLD]
    print(f"\nactives above the {THRESHOLD:g} ug/mL inclusion threshold: "
          f"{len(above)}")
    unverified = everything["PMID_verification_tier"].fillna("").str.startswith(
        ("C", "D")).sum()
    print(f"MIC values whose primary source is unproven or not found: "
          f"{unverified} of {len(everything)}")
    print(f"\nwritten to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
