"""The software and methods actually used, with the citation for each.

    python methods_report.py

Writes results/software_and_citations.csv.
"""

import os
import platform
import sys

import pandas as pd

from config import RESULTS_DIR

PACKAGES = [
    ("numpy", "Array arithmetic throughout",
     "Harris et al. 2020, Nature 585:357. doi:10.1038/s41586-020-2649-2"),
    ("pandas", "Tables and result files",
     "McKinney 2010, Proc. 9th Python in Science Conf. doi:10.25080/Majora-92bf1922-00a"),
    ("sklearn", "Random forest, SVM, AdaBoost, gradient boosting, grid "
                "search, metrics",
     "Pedregosa et al. 2011, JMLR 12:2825"),
    ("xgboost", "Gradient-boosted trees",
     "Chen and Guestrin 2016, KDD '16, 785. doi:10.1145/2939672.2939785"),
    ("shap", "Feature attribution for the random forest, via "
             "shap.TreeExplainer",
     "Lundberg and Lee 2017, Adv. Neural Inf. Process. Syst. 30:4765 for "
     "the SHAP framework (cite this, not the arXiv preprint), together "
     "with Lundberg, Erion, Chen, DeGrave, Prutkin, Nair, Katz, "
     "Himmelfarb, Bansal and Lee 2020, Nat. Mach. Intell. 2:56-67. "
     "doi:10.1038/s42256-019-0138-9, which is the TreeExplainer algorithm "
     "this code actually calls and the citation the shap documentation "
     "asks for when tree models are explained (PMID 32607472)"),
    ("Bio", "Sequence handling, molecular weight, isoelectric point, and "
            "the Eisenberg and Vihinen scales",
     "Cock et al. 2009, Bioinformatics 25:1422. doi:10.1093/bioinformatics/btp163"),
    ("umap", "Projection of the descriptor space in Figure 3",
     "McInnes, Healy, Saul and Grossberger 2018, J. Open Source Softw. "
     "3(29):861. doi:10.21105/joss.00861 for the umap-learn package, and "
     "McInnes, Healy and Melville 2018, arXiv:1802.03426 for the method. "
     "These are two different papers with different author lists; the "
     "single combined entry given in the first version of this file was "
     "wrong and should not be reused"),
    ("scipy", "Spearman correlation, Mann-Whitney tests",
     "Virtanen et al. 2020, Nat. Methods 17:261. doi:10.1038/s41592-019-0686-2"),
    ("matplotlib", "All figures",
     "Hunter 2007, Comput. Sci. Eng. 9:90. doi:10.1109/MCSE.2007.55"),
]

OTHER = [
    ("Eisenberg normalized consensus hydrophobicity scale", "",
     "Descriptor Hydrophobicity_Eisenberg",
     "Eisenberg, Schwarz, Komaromy and Wall 1984, J. Mol. Biol. 179:125. "
     "doi:10.1016/0022-2836(84)90309-7 (the paper Biopython's "
     "ProtParamData attributes the scale to; the Faraday Symp. Chem. Soc. "
     "17:109 paper is a different one and should not be cited here)"),
    ("Vihinen flexibility scale", "", "Descriptor Flexibility_Vihinen",
     "Vihinen, Torkkila and Riikonen 1994, Proteins 19:141. "
     "doi:10.1002/prot.340190207"),
    ("Identity clustering, CD-HIT convention", "",
     "make_split.py clusters by pairwise identity over the shorter "
     "sequence. This is NOT CD-HIT; cite CD-HIT only if CD-HIT is run",
     "Fu, Niu, Zhu, Wu and Li 2012, Bioinformatics 28:3150. "
     "doi:10.1093/bioinformatics/bts565"),
]


def version(name):
    try:
        module = __import__(name)
    except ImportError:
        return "not installed"
    return getattr(module, "__version__", "unknown")


def main():
    rows = [{"component": "Python", "version": platform.python_version(),
             "used_for": "All analysis", "citation": "python.org"}]
    for name, used_for, citation in PACKAGES:
        rows.append({"component": name, "version": version(name),
                     "used_for": used_for, "citation": citation})
    for component, ver, used_for, citation in OTHER:
        rows.append({"component": component, "version": ver,
                     "used_for": used_for, "citation": citation})

    table = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table.to_csv(os.path.join(RESULTS_DIR, "software_and_citations.csv"),
                 index=False)
    print(table[["component", "version"]].to_string(index=False))

    gaps = table[table["version"] == "not applicable"]
    print(f"\n{len(gaps)} entries are citations with no code behind "
          f"them in this repository:")
    for _, row in gaps.iterrows():
        print(f"  - {row['component']}")
    print(f"\nwritten to {RESULTS_DIR}/software_and_citations.csv")


if __name__ == "__main__":
    main()
