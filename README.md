# AMP-ML

Machine-learning pipeline for predicting antimicrobial activity of short
peptides against *Klebsiella pneumoniae*, *Escherichia coli* and
*Pseudomonas aeruginosa*, and for the descriptor-guided redesign that
produced the peptide SST-01 (`CKRAKTIAIAKVLKLVPRKKC`).

This repository is the computational record only. It contains the data the
models were trained on, the code that produced every number, and the
outputs of a complete run. It contains no laboratory measurements.

## What the pipeline does

1. **Data.** Peptide records are read from the deposited tables, labelled
   active or inactive per pathogen, and reduced to a fixed descriptor
   vector: length, net charge at pH 7, isoelectric point, molecular
   weight, residue counts, and the Eisenberg and Vihinen scale means.
2. **Splitting.** Sequences are clustered at 70 % pairwise identity over
   the shorter sequence, and the split is taken over clusters, so no
   cluster spans train and test. `similarity_analysis.py` reports the
   identity actually achieved.
3. **Models.** Random forest, SVM, AdaBoost, gradient boosting and
   XGBoost are tuned by grid search with cross-validated F1 and fitted
   separately for each pathogen.
4. **Evaluation.** Each model is scored on its held-out test set, with
   bootstrap confidence intervals over 2000 replicates.
5. **Controls.** Y-randomization, a residue-shuffling control that leaves
   composition unchanged, and single-descriptor baselines, which together
   establish how much of the performance is composition and charge.
6. **Interpretation.** SHAP and permutation importance for the random
   forest.
7. **Design.** The descriptor rules are applied to inactive templates,
   the modified sequences are re-scored, and every candidate is audited
   against the stated selection filters.

## Running it

```
pip install -r requirements.txt
python run_all.py
```

A full run takes roughly twenty minutes on a laptop. Tables are written
to `results/` and plots to `figures/`. Every step reads only what earlier
steps wrote, so a clean checkout reproduces the deposited outputs.

To re-score the five design candidates on their own:

```
python src/table1_candidates.py
```

## Results

| Pathogen | Random forest AUROC (95 % CI) | AUPRC | F1 | MCC |
|---|---|---|---|---|
| *K. pneumoniae* | 0.994 (0.980–1.000) | 0.975 | 0.914 | 0.895 |
| *E. coli* | 0.965 (0.921–0.993) | 0.889 | 0.789 | 0.735 |
| *P. aeruginosa* | 0.990 (0.971–1.000) | 0.945 | 0.783 | 0.777 |

Across the fifteen pathogen–model fits the confidence intervals overlap,
so no single algorithm is distinguishable as the best.

SST-01 was designed from an inactive 19-residue template
(`DEGKTIAIGKVLKLVPEKD`). Its predicted probability rises from 0.12, 0.03
and 0.05 for the template to 0.83, 0.84 and 0.68 for the modified
sequence, against *K. pneumoniae*, *E. coli* and *P. aeruginosa*.

## What these numbers do and do not show

These are the limits of the computational work, stated so that the
results are not read for more than they carry.

- **The classifier behaves largely as a charge detector.** Net charge and
  isoelectric point dominate feature importance, and either descriptor
  alone reaches an AUROC of about 0.93. The models should be read as
  identifying which descriptors separate the classes, not as models of
  antimicrobial mechanism.
- **The descriptors ignore residue order.** Shuffling a sequence while
  holding its composition fixed changes the predicted probability by at
  most 0.03. Predictions therefore reflect composition, and no
  position-specific conclusion can be drawn from them.
- **The negative class is defined by absence of annotation**, not by
  measured inactivity. This is known to bias antimicrobial-peptide
  benchmarks, so the test metrics should not be read as estimates of
  prospective accuracy.
- **The three models share one inactive pool**, so they are not three
  independent demonstrations.
- **A minority of MIC values are database-derived** and were not traced
  to a primary measurement.
- **Prospective validation rests on one sequence.** Of the five
  candidates, only SST-01 was taken forward, so there is no estimate of
  the false-positive rate.
- **Three of the five candidates do not satisfy the stated filters.**
  `results/table1_filters.csv` records this candidate by candidate. They
  are kept so the shortlist as generated remains on record, and should be
  read as illustrative modifications rather than filter-passing
  candidates.

## Layout

```
data/raw/      peptide records, by pathogen
src/           the pipeline, one step per file
results/       every table a run produces
figures/       every plot a run produces
run_all.py     runs all of it in order
```

`results/software_and_citations.csv` records the version of every package
used and the paper to cite for each.

## Citation

Roeub, S.; Kanthawong, S.; Srisongkram, T. Machine learning-guided design
and optimization of an antimicrobial peptide. Manuscript under review.
