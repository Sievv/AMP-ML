"""Table 2: physicochemical comparison of the parent peptide and SST-01,
with each quantity named for what is computed, and the theoretical mass
of each chemical form the sequence can take.

    python table2.py

Writes results/table2_physicochemical.csv and results/table2_masses.csv.
"""

import os

import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from config import RESULTS_DIR
from features import (EISENBERG_SCALE, FLEXIBLE_SET, HELIX_SET,
                      HYDROPHOBIC_SET, SHEET_SET, TURN_SET, VIHINEN_SCALE,
                      _scale_mean)

PARENT = "DEGKTIAIGKVLKLVPEKD"
SST01 = "CKRAKTIAIAKVLKLVPRKKC"

WATER = 18.01056
PROTON = 1.00727646
AMIDATION = -0.98402
DISULFIDE = -2.01565

OBSERVED_MZ = {
    PARENT: {5: 411.78, 4: 514.42, 3: 685.60, 2: 1027.93},
    SST01: {6: 395.77, 5: 474.70, 4: 593.15, 3: 790.53},
}

MONOISOTOPIC = {
    "A": 71.03711, "C": 103.00919, "D": 115.02694, "E": 129.04259,
    "F": 147.06841, "G": 57.02146, "H": 137.05891, "I": 113.08406,
    "K": 128.09496, "L": 113.08406, "M": 131.04049, "N": 114.04293,
    "P": 97.05276, "Q": 128.05858, "R": 156.10111, "S": 87.03203,
    "T": 101.04768, "V": 99.06841, "W": 186.07931, "Y": 163.06333,
}

def observed_mass(seq):
    charges = OBSERVED_MZ[seq]
    return sum(z * (mz - PROTON) for z, mz in charges.items()) / len(charges)


ROWS = [
    ("Sequence", lambda s: s, None),
    ("Length (residues)", lambda s: len(s), None),
    ("Net charge at pH 7 (K+R+H-D-E)",
     lambda s: s.count("K") + s.count("R") + s.count("H")
     - s.count("D") - s.count("E"), None),
    ("Isoelectric point (ProtParam)",
     lambda s: ProteinAnalysis(s).isoelectric_point(), 2),
    ("Average mass, free acid, reduced, theoretical (Da)",
     lambda s: ProteinAnalysis(s).molecular_weight(), 2),
    ("Average mass, observed by ESI-MS (Da)", observed_mass, 2),
    ("Cysteine residues", lambda s: s.count("C"), None),
    ("Hydrophobic residues, fraction in AVILMFWP",
     lambda s: sum(r in HYDROPHOBIC_SET for r in s) / len(s), 3),
    ("Mean hydrophobicity, Eisenberg scale",
     lambda s: _scale_mean(s, EISENBERG_SCALE), 3),
    ("Flexible residues, fraction in AFILMVWY",
     lambda s: sum(r in FLEXIBLE_SET for r in s) / len(s), 3),
    ("Mean flexibility, Vihinen scale",
     lambda s: _scale_mean(s, VIHINEN_SCALE), 3),
    ("Helix-favouring residues, count in AFILMVWY",
     lambda s: sum(r in HELIX_SET for r in s), None),
    ("Sheet-favouring residues, count in FWY",
     lambda s: sum(r in SHEET_SET for r in s), None),
    ("Turn-favouring residues, count in GP",
     lambda s: sum(r in TURN_SET for r in s), None),
]


def monoisotopic(seq, amidated=False, disulfide=False):
    mass = sum(MONOISOTOPIC[r] for r in seq) + WATER
    if amidated:
        mass += AMIDATION
    if disulfide:
        mass += DISULFIDE * (seq.count("C") // 2)
    return mass


def average(seq, amidated=False, disulfide=False):
    mass = ProteinAnalysis(seq).molecular_weight()
    if amidated:
        mass += AMIDATION
    if disulfide:
        mass += DISULFIDE * (seq.count("C") // 2)
    return mass


def descriptors():
    rows = []
    for label, fn, places in ROWS:
        a, b = fn(PARENT), fn(SST01)
        if places is not None:
            a, b = round(a, places), round(b, places)
        change = ""
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            delta = b - a
            change = f"{delta:+.{places or 0}f}"
        rows.append({"Feature": label, "Parent peptide": a,
                     "SST-01": b, "Change": change})
    return pd.DataFrame(rows)


def masses():
    forms = [("Free acid, reduced", False, False),
             ("Free acid, one disulfide", False, True),
             ("C-terminal amide, reduced", True, False),
             ("C-terminal amide, one disulfide", True, True)]
    rows = []
    for name, amide, ss in forms:
        rows.append({
            "Form": name,
            "Parent average (Da)": round(average(PARENT, amide, ss), 2),
            "Parent monoisotopic (Da)":
                round(monoisotopic(PARENT, amide, ss), 3),
            "SST-01 average (Da)": round(average(SST01, amide, ss), 2),
            "SST-01 monoisotopic (Da)":
                round(monoisotopic(SST01, amide, ss), 3)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table = descriptors()
    mass_table = masses()
    table.to_csv(f"{RESULTS_DIR}/table2_physicochemical.csv", index=False)
    mass_table.to_csv(f"{RESULTS_DIR}/table2_masses.csv", index=False)
    print(table.to_string(index=False))
    print()
    print(mass_table.to_string(index=False))


if __name__ == "__main__":
    main()
