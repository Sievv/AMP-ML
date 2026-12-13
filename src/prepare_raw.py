"""Build data/raw/ from the curated workbook, which is the source of record.

    python prepare_raw.py
"""

import csv
import os
import sys
from collections import Counter

from config import DATA_DIR, RAW_DIR, VALID_PATHOGENS, WORKBOOK
from xlsx import table

SHEETS = {"klebsiella": "KP active", "ecoli": "EC active",
          "pseudomonas": "PS active"}
INACTIVE_SHEET = "Inactive (shared)"
SOURCE_SHEET = "Source"

MIC_COLUMNS = ["ID", "Sequence", "MIC_ugml", "Endpoint", "Evidence_status",
               "Source_database", "Strain", "Medium", "Assay_additive",
               "Value_as_reported", "Reference_PMID",
               "PMID_verification_tier", "Split_in_workbook"]


def write_tsv(path, rows, columns, delimiter="\t"):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns,
                                delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify(pathogen, active, inactive, source):
    out = os.path.join(RAW_DIR, pathogen)
    problems = []

    with open(os.path.join(out, "raw_sequences.csv"), encoding="utf-8") as f:
        written = list(csv.DictReader(f, delimiter="\t"))
    got_active = Counter(r["Sequence"] for r in written if r["Activity"] == "1")
    got_inactive = Counter(r["Sequence"] for r in written if r["Activity"] == "0")
    want_active = Counter(r["Sequence"] for r in active)
    want_inactive = Counter(r["Sequence"] for r in inactive)

    if got_active != want_active:
        problems.append(f"actives differ by {len(set(got_active) ^ set(want_active))} sequences")
    if got_inactive != want_inactive:
        problems.append(f"inactives differ by {len(set(got_inactive) ^ set(want_inactive))} sequences")
    both = set(got_active) & set(got_inactive)
    if both:
        problems.append(f"{len(both)} sequences labelled both active and inactive")
    for label, counts in (("active", got_active), ("inactive", got_inactive)):
        repeats = sum(n - 1 for n in counts.values() if n > 1)
        if repeats:
            problems.append(f"{repeats} duplicate {label} sequences")

    with open(os.path.join(out, "mic.csv"), encoding="utf-8") as f:
        mic = list(csv.DictReader(f))
    if {r["ID"] for r in mic} != {r["ID"] for r in active}:
        problems.append("mic.csv IDs do not match the active sheet")
    want_mic = {r["ID"]: r["MIC_ugml"] for r in active}
    off = [r["ID"] for r in mic
           if float(r["MIC_ugml"]) != float(want_mic[r["ID"]])]
    if off:
        problems.append(f"{len(off)} MIC values differ from the workbook")
    blank = [r["ID"] for r in mic if not r["MIC_ugml"]]
    if blank:
        problems.append(f"{len(blank)} actives without an MIC")
    unsourced = [r["ID"] for r in active if r["ID"] not in source]
    if unsourced:
        problems.append(f"{len(unsourced)} actives with no Source row")

    status = "PASS" if not problems else "FAIL"
    print(f"  [{status}] {pathogen:12s} {len(want_active)} active, "
          f"{len(want_inactive)} inactive, {len(mic)} MIC values match "
          f"the workbook")
    for problem in problems:
        print(f"         {problem}")
    return not problems


def main():
    if not os.path.exists(WORKBOOK):
        raise SystemExit(f"Workbook not found: {WORKBOOK}")

    inactive = table(WORKBOOK, INACTIVE_SHEET)
    source = {row["ID"]: row for row in table(WORKBOOK, SOURCE_SHEET)}
    actives = {}

    for pathogen in VALID_PATHOGENS:
        active = actives[pathogen] = table(WORKBOOK, SHEETS[pathogen])
        out = os.path.join(RAW_DIR, pathogen)
        os.makedirs(out, exist_ok=True)

        sequences = ([{"Sequence": r["Sequence"], "Activity": 1} for r in active]
                     + [{"Sequence": r["Sequence"], "Activity": 0} for r in inactive])
        write_tsv(os.path.join(out, "raw_sequences.csv"), sequences,
                  ["Sequence", "Activity"])

        mic = []
        for row in active:
            record = dict(source.get(row["ID"], {}))
            record.update({"ID": row["ID"], "Sequence": row["Sequence"],
                           "MIC_ugml": row["MIC_ugml"],
                           "Endpoint": row["Endpoint"],
                           "Split_in_workbook": row["Split"]})
            mic.append(record)
        write_tsv(os.path.join(out, "mic.csv"), mic, MIC_COLUMNS,
                  delimiter=",")

        missing = sum(1 for r in mic if not r["MIC_ugml"])
        unsourced = sum(1 for r in mic if r["ID"] not in source)
        print(f"{pathogen:12s} {len(active):3d} active + {len(inactive)} "
              f"inactive = {len(sequences)}  MIC missing {missing}  "
              f"no source row {unsourced}")

    print(f"written under {DATA_DIR}")

    print("\nchecking what was written against the workbook:")
    ok = all(verify(p, actives[p], inactive, source) for p in VALID_PATHOGENS)
    if not ok:
        sys.exit("data/raw/ does not match the workbook")


if __name__ == "__main__":
    main()
