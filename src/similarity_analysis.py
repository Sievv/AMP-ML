"""Train/test sequence similarity analysis.

Writes similarity_analysis.csv beside the partition measured: results/ for

    python similarity_analysis.py                 # the current partitions

    python similarity_analysis.py --dir other     # a named partition dir
"""

import argparse
import os

import numpy as np
import pandas as pd
from Bio import Align

from config import (RAW_DIR, PROCESSED_DIR, DATA_DIR, PROJECT_ROOT,
                    RESULTS_DIR, VALID_PATHOGENS, SEQUENCE_COLUMN)
from features import build_feature_table, AMINO_ACIDS

_aligner = Align.PairwiseAligner(mode="global", match_score=1,
                                 mismatch_score=0, open_gap_score=-10,
                                 extend_gap_score=-0.5)

THRESHOLDS = [0.70, 0.80, 0.90]


def identity(a, b):
    score = _aligner.score(a, b) / min(len(a), len(b))
    return min(max(score, 0.0), 1.0)


def recover_sequences(pathogen, processed_dir):
    assignment = os.path.join(processed_dir, pathogen, "split_assignment.csv")
    if os.path.exists(assignment):
        frame = pd.read_csv(assignment)
        return (frame[frame.split == "train"][SEQUENCE_COLUMN].tolist(),
                frame[frame.split == "test"][SEQUENCE_COLUMN].tolist())

    raw = pd.read_csv(f"{RAW_DIR}/{pathogen}/raw_sequences.csv", sep="\t")
    rebuilt = build_feature_table(raw[SEQUENCE_COLUMN])
    key_columns = ["Length", "Hydrophobicity", "Flexibility"] + list(AMINO_ACIDS)

    lookup = {}
    for row, sequence in zip(rebuilt[key_columns].round(6).values,
                             raw[SEQUENCE_COLUMN]):
        lookup.setdefault(tuple(row), []).append(sequence)
    ambiguous = sum(len(v) - 1 for v in lookup.values())
    if ambiguous:
        print(f"  note: {pathogen}: {ambiguous} sequence(s) share a feature "
              f"key with another; each row takes a distinct sequence from "
              f"its group, so group members may be interchanged")

    out = {}
    for split in ("train", "test"):
        frame = pd.read_csv(f"{processed_dir}/{pathogen}/X_{split}.csv")
        keys = [tuple(r) for r in frame[key_columns].round(6).values]
        matched = []
        for key in keys:
            group = lookup.get(key)
            if group:
                matched.append(group.pop(0))
        out[split] = matched
        if len(matched) < len(keys):
            print(f"  note: {pathogen} {split}: matched "
                  f"{len(matched)} of {len(keys)} rows")
    return out["train"], out["test"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=None,
                        help="partition directory under data/, "
                             "e.g. processed")
    args = parser.parse_args()
    processed_dir = (os.path.join(DATA_DIR, args.dir) if args.dir
                     else PROCESSED_DIR)
    suffix = os.path.basename(processed_dir).replace("processed", "")
    results_dir = (os.path.join(PROJECT_ROOT, f"results{suffix}") if suffix
                   else RESULTS_DIR)

    rows = []
    for pathogen in VALID_PATHOGENS:
        train, test = recover_sequences(pathogen, processed_dir)
        best = np.array([max(identity(s, t) for t in train) for s in test])
        record = {"pathogen": pathogen, "n_train": len(train),
                  "n_test": len(test),
                  "median_max_identity": round(float(np.median(best)), 4),
                  "max_identity": round(float(best.max()), 4)}
        for threshold in THRESHOLDS:
            independent = float((best < threshold).mean()) * 100
            record[f"independent_at_{int(threshold * 100)}pc"] = round(independent, 1)
        rows.append(record)
        print(f"{pathogen:12s} " + "  ".join(
            f"{int(t * 100)}%: {record[f'independent_at_{int(t * 100)}pc']:5.1f}% independent"
            for t in THRESHOLDS))

    out = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "similarity_analysis.csv")
    out.to_csv(path, index=False)
    print(f"\nwritten to {path}")

    cross = cross_dataset(processed_dir)
    cross_path = os.path.join(results_dir, "similarity_cross_dataset.csv")
    cross.to_csv(cross_path, index=False)
    print("\nacross datasets, test of one against training of another:")
    print(cross.to_string(index=False))
    print("\nThe inactive class is one pool shared by all three models, so it "
          "is identical across datasets by construction. The active class "
          "overlaps only where a peptide was tested against more than one "
          "species. Each model is trained and tested within its own pathogen, "
          "so neither overlaps a single result; both mean the three models "
          "are not three independent validations and must not be pooled.")
    print(f"\nwritten to {cross_path}")


def labelled_split(pathogen, processed_dir):
    frame = pd.read_csv(os.path.join(processed_dir, pathogen,
                                     "split_assignment.csv"))
    return {split: group for split, group in frame.groupby("split")}


def cross_dataset(processed_dir):
    splits = {p: labelled_split(p, processed_dir) for p in VALID_PATHOGENS}
    rows = []
    for test_pathogen in VALID_PATHOGENS:
        for train_pathogen in VALID_PATHOGENS:
            if train_pathogen == test_pathogen:
                continue
            for label, class_name in [(1, "active"), (0, "inactive")]:
                test = splits[test_pathogen]["test"]
                train = splits[train_pathogen]["train"]
                test = test[test["Activity"] == label][SEQUENCE_COLUMN]
                train = train[train["Activity"] == label][SEQUENCE_COLUMN]
                if test.empty or train.empty:
                    continue
                best = np.array([max(identity(s, t) for t in train)
                                 for s in test])
                record = {"test_set": test_pathogen,
                          "training_set": train_pathogen,
                          "class": class_name, "n_test": len(test),
                          "median_max_identity": round(
                              float(np.median(best)), 4),
                          "max_identity": round(float(best.max()), 4),
                          "shared_verbatim_pc": round(
                              float((best >= 1.0).mean()) * 100, 1)}
                for threshold in THRESHOLDS:
                    record[f"independent_at_{int(threshold * 100)}pc"] = round(
                        float((best < threshold).mean()) * 100, 1)
                rows.append(record)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
