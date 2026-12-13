"""Run the whole pipeline, from the raw peptide records to SST-01.

    python run_all.py

Every step writes its output to results/ or figures/ and reads only what
earlier steps wrote, so the run is reproducible from a clean checkout.
Steps are independent processes: if one fails the run stops and reports
which step it was.
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")

DATA_STEPS = [
    ("prepare_raw.py",
     "Read the peptide records and write one table per pathogen"),
    ("prepare_data.py",
     "Label the records, assemble the shared inactive pool and compute "
     "every descriptor"),
    ("make_split.py",
     "Cluster at 70 percent identity and split so that no cluster spans "
     "train and test"),
    ("similarity_analysis.py",
     "Measure identity between the train and test sets"),
    ("redundancy_report.py",
     "Count how many records came from each source database"),
    ("mic_report.py",
     "Summarise the reported MIC values behind the active class"),
]

MODEL_STEPS = [
    ("pipeline.py",
     "Tune and fit random forest, SVM, AdaBoost, gradient boosting and "
     "XGBoost for each pathogen, score each on its held-out test set, "
     "run Y-randomization, and write the SHAP and permutation importance"),
    ("bootstrap_ci.py",
     "Bootstrap confidence intervals for every test metric"),
    ("baseline_comparison.py",
     "Compare the models against single-descriptor baselines"),
    ("confound_check.py",
     "Y-randomization, residue shuffling and single-descriptor AUROC"),
    ("umap_projection.py", "Project the descriptor space"),
]

DESIGN_STEPS = [
    ("design_peptides.py",
     "Apply the substitution rules to the inactive pool"),
    ("design_rules_sst01.py",
     "Reproduce the five candidate sequences from their templates"),
    ("predict_peptides.py",
     "Score the designed peptides with the fitted models"),
    ("table1_candidates.py",
     "Re-score the five candidates and audit them against every "
     "selection filter"),
    ("table2.py",
     "Compare the parent peptide and SST-01 descriptor by descriptor"),
    ("validation_candidates.py",
     "Record the prospective predictions before any experiment"),
]

FIGURE_STEPS = [
    ("plot_figure2.py", "Dataset composition"),
    ("plot_figure3.py", "Descriptor space and correlation networks"),
    ("plot_figure4.py", "Descriptor distributions by class"),
    ("plot_figure5.py", "Model comparison with confidence intervals"),
    ("methods_report.py", "Package versions and the citation for each"),
    ("verify_all.py", "Re-check every result file against its source"),
]

STAGES = [
    ("Data", DATA_STEPS),
    ("Models", MODEL_STEPS),
    ("Design", DESIGN_STEPS),
    ("Figures and checks", FIGURE_STEPS),
]


def run(script, label):
    print(f"  {script:<28} {label}", flush=True)
    started = time.time()
    result = subprocess.run([sys.executable, script], cwd=SRC,
                            capture_output=True, text=True)
    if result.returncode:
        print(f"\n{script} failed with code {result.returncode}\n")
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])
        return False
    print(f"  {'':<28} done in {time.time() - started:.1f} s", flush=True)
    return True


def main():
    for folder in ("results", "figures"):
        os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    for stage, steps in STAGES:
        print(f"\n{stage}")
        for script, label in steps:
            if not run(script, label):
                return 1
    print("\nComplete. Every table is in results/ and every plot in "
          "figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
