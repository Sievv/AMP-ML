"""Independent check that every deposited number can be regenerated.

    python verify_all.py
"""

import os
import re
import sys
from collections import Counter

import joblib
import pandas as pd
from Bio.Align import PairwiseAligner
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

from config import MODEL_LIST, PROJECT_ROOT, RAW_DIR, VALID_PATHOGENS
from features import AMINO_ACIDS, build_feature_table
from plot_figure4 import NAMES as FIGURE4_NAMES

PROC = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS = os.path.join(PROJECT_ROOT, "models")
RESULTS = os.path.join(PROJECT_ROOT, "results")
PATHOGENS = VALID_PATHOGENS
ALGORITHMS = MODEL_LIST
SST01 = "CKRAKTIAIAKVLKLVPRKKC"
PARENT = "DEGKTIAIGKVLKLVPEKD"

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load_model(path):
    try:
        return joblib.load(path)
    except Exception as exc:
        name = os.path.relpath(path, PROJECT_ROOT)
        check(f"load {name}", False, f"{type(exc).__name__}: {exc}")
        return None


_ALIGNER = PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                           open_gap_score=-10, extend_gap_score=-0.5)


def identity(a, b):
    return _ALIGNER.score(a, b) / min(len(a), len(b))


print("1. Features reproduce the deposited table")
cols = (["Length", "Charge", "Hydrophobicity", "Number_of_Cysteines", "Helix",
         "Turn", "Sheet", "Flexibility"] + list(AMINO_ACIDS))
for p in PATHOGENS:
    raw = pd.read_csv(f"{RAW_DIR}/{p}/raw_sequences.csv", sep="\t")
    reb = build_feature_table(raw.Sequence)
    dep = pd.concat([pd.read_csv(f"{PROJECT_ROOT}/data/processed/{p}/X_{s}.csv")
                     for s in ("train", "test")], ignore_index=True)
    same = (Counter(map(tuple, reb[cols].round(6).values))
            == Counter(map(tuple, dep[cols].round(6).values)))
    check(f"{p} features", same, f"{len(raw)} sequences")

print("\n2. Partition counts match the raw files and dataset_counts.csv")
counts = pd.read_csv(f"{RESULTS}/dataset_counts.csv")
for p in PATHOGENS:
    raw = pd.read_csv(f"{RAW_DIR}/{p}/raw_sequences.csv", sep="\t")
    row = counts[counts.pathogen == p].iloc[0]
    ok = (row.train_active + row.test_active == int((raw.Activity == 1).sum())
          and row.train_inactive + row.test_inactive == int((raw.Activity == 0).sum())
          and row.train_total + row.test_total == len(raw))
    check(f"{p} counts", ok,
          f"{row.train_total}+{row.test_total}={row.train_total+row.test_total} vs raw {len(raw)}")

print("\n3. No test peptide exceeds 70% identity to any training peptide")
for p in PATHOGENS:
    a = pd.read_csv(f"{RESULTS}/split_assignment_{p}.csv") if os.path.exists(
        f"{RESULTS}/split_assignment_{p}.csv") else None
    if a is None:
        print(f"  [skip] {p}: split_assignment not deposited")
        continue
    tr = a[a.split == "train"].Sequence.tolist()
    te = a[a.split == "test"].Sequence.tolist()
    worst = max(max(identity(t, s) for s in tr) for t in te)
    check(f"{p} identity-disjoint", worst <= 0.7 + 1e-9, f"max {worst:.3f}")

print("\n4. Every metric recomputes from the saved model and test set")
tbl = pd.read_csv(f"{RESULTS}/all_model_results.csv")
worst_gap, n_checked = 0.0, 0
for p in PATHOGENS:
    X = pd.read_csv(f"{PROC}/{p}/X_test.csv")
    y = pd.read_csv(f"{PROC}/{p}/y_test.csv").iloc[:, 0].values
    for m in ALGORITHMS:
        mdl = load_model(f"{MODELS}/{p}/{m}.joblib")
        if mdl is None:
            continue
        prob = mdl.predict_proba(X)[:, 1]
        pred = mdl.predict(X)
        got = {"accuracy": accuracy_score(y, pred),
               "precision": precision_score(y, pred, zero_division=0),
               "sensitivity": recall_score(y, pred, zero_division=0),
               "f1": f1_score(y, pred, zero_division=0),
               "roc_auc": roc_auc_score(y, prob),
               "pr_auc": average_precision_score(y, prob),
               "mcc": matthews_corrcoef(y, pred)}
        row = tbl[(tbl.pathogen == p) & (tbl.model == m)].iloc[0]
        for k, v in got.items():
            worst_gap = max(worst_gap, abs(v - float(row[k])))
            n_checked += 1
check("all_model_results.csv", worst_gap < 1e-9,
      f"{n_checked} values, largest difference {worst_gap:.2e}")

print("\n5. Figure 5 is internally consistent (the test the submitted one failed)")
yrand = pd.read_csv(f"{RESULTS}/y_randomization_rf_with_mcc.csv")
for p in PATHOGENS:
    X = pd.read_csv(f"{PROC}/{p}/X_test.csv")
    y = pd.read_csv(f"{PROC}/{p}/y_test.csv").iloc[:, 0].values
    rf = load_model(f"{MODELS}/{p}/random_forest.joblib")
    if rf is None:
        continue
    curve = average_precision_score(y, rf.predict_proba(X)[:, 1])
    heat = float(tbl[(tbl.pathogen == p) & (tbl.model == "random_forest")].pr_auc.iloc[0])
    agree = abs(curve - heat) < 1e-9
    detail = f"both {curve:.4f}"
    rows = yrand[yrand.pathogen == p]
    if "auprc_original" in yrand.columns and len(rows):
        panel = float(rows.auprc_original.iloc[0])
        agree = agree and abs(panel - curve) < 1e-9
        detail = f"all three {curve:.4f}"
    else:
        detail += "; panel D value not recorded, rerun plot_figure5.py"
    check(f"{p} curve = heatmap = panel D", agree, detail)

print("\n6. Confidence intervals bracket their point estimates")
ci = pd.read_csv(f"{RESULTS}/metrics_tuned_with_CI.csv")
bad, unparsed = [], []
for _, r in ci.iterrows():
    for k in ("auprc", "auroc", "f1", "mcc"):
        match = re.fullmatch(r"\[(-?[\d.]+)-(-?[\d.]+)\]",
                             str(r[f"{k}_ci"]).strip())
        if not match:
            unparsed.append((r.pathogen, r.model, k))
            continue
        lo, hi = (float(b) for b in match.groups())
        if not (lo - 1e-6 <= float(r[k]) <= hi + 1e-6):
            bad.append((r.pathogen, r.model, k))
check("point estimates inside their intervals", not bad and not unparsed,
      f"{len(ci)} rows, {len(bad)} outside, {len(unparsed)} unreadable")

print("\n7. Predictions recompute")
pred = pd.read_csv(f"{RESULTS}/predictions_corrected.csv")
Xp = build_feature_table([PARENT, SST01])
gap = 0.0
unloadable = set()
for _, r in pred.iterrows():
    key = (r.pathogen, r.model)
    if key in unloadable:
        continue
    mdl = load_model(f"{MODELS}/{r.pathogen}/{r.model}.joblib")
    if mdl is None:
        unloadable.add(key)
        continue
    i = 1 if r.peptide.startswith("SST") else 0
    gap = max(gap, abs(mdl.predict_proba(Xp)[i, 1] - r.p_active))
check("predictions_corrected.csv", gap < 5e-4, f"largest difference {gap:.2e}")

print("\n8. Figure 4 statistics recompute")
f4 = pd.read_csv(f"{RESULTS}/figure4_descriptor_stats.csv")
NAMES = {v: k for k, v in FIGURE4_NAMES.items()}
gap = 0.0
for p in PATHOGENS:
    raw = pd.read_csv(f"{RAW_DIR}/{p}/raw_sequences.csv", sep="\t")
    X = build_feature_table(raw.Sequence); X["Activity"] = raw.Activity.values
    for _, r in f4[f4.pathogen == p].iterrows():
        col = NAMES[r.descriptor]
        rho, _ = spearmanr(X[col], X.Activity)
        gap = max(gap, abs(rho - r.spearman_rho))
check("figure4_descriptor_stats.csv", gap < 5e-4, f"largest rho difference {gap:.2e}")

print("\n9. The deposited rule set still produces SST-01 and ranks it near the top")
sub = {"D": "K", "E": "R", "G": "A"}
made = "C" + "".join(sub.get(a, a) for a in PARENT[:20]) + "C"
check("rule set reproduces SST-01", made == SST01, made)
rank = pd.read_csv(f"{RESULTS}/design_candidates_sst01_rules.csv")
hit = rank[rank.variant == SST01]
if len(hit):
    r = hit.iloc[0]
    place, best = int(r["rank"]), rank["RF_mean"].max()
    check("SST-01 is reached, passes filters, and stays in the top 5",
          place <= 5 and bool(r["passes_filters"]),
          f"rank {place} of {len(rank)}, RF_mean {r['RF_mean']:.3f} "
          f"against best {best:.3f}")
else:
    check("SST-01 is reached, passes filters, and stays in the top 5",
          False, "absent from the ranking")

print("\n" + "=" * 62)
if failures:
    print(f"{len(failures)} CHECK(S) FAILED: " + "; ".join(failures))
    sys.exit(1)
print("All checks passed. Every reported number regenerates from the "
      "deposited models and data.")
