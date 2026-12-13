"""UMAP projection of the peptide feature space (Figure 3).

    python umap_projection.py

Writes results/umap_coordinates.csv and figures/umap_<pathogen>.png.
"""

import os

import pandas as pd
import umap
from sklearn.preprocessing import StandardScaler

from config import (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, VALID_PATHOGENS,
                    RANDOM_STATE)
from plot_style import ACTIVE, BI, INACTIVE, SPECIES, apply_style, plt, save

N_NEIGHBORS = 15
MIN_DIST = 0.1
METRIC = "euclidean"
N_COMPONENTS = 2


def main():
    apply_style()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    frames = []
    print("writing:")

    for pathogen in VALID_PATHOGENS:
        X = pd.concat(
            [pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/X_{s}.csv")
             for s in ("train", "test")], ignore_index=True)
        y = pd.concat(
            [pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/y_{s}.csv")
             for s in ("train", "test")], ignore_index=True).squeeze()
        split = (["train"] * len(pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/X_train.csv"))
                 + ["test"] * len(pd.read_csv(f"{PROCESSED_DIR}/{pathogen}/X_test.csv")))

        Z = StandardScaler().fit_transform(X)
        reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                            metric=METRIC, n_components=N_COMPONENTS,
                            random_state=RANDOM_STATE)
        embedding = reducer.fit_transform(Z)

        frame = pd.DataFrame(embedding, columns=["UMAP1", "UMAP2"])
        frame["Activity"] = y.values
        frame["split"] = split
        frame["pathogen"] = pathogen
        frames.append(frame)

        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        for label, name, colour in ((0, "No reported activity", INACTIVE),
                                    (1, "Active", ACTIVE)):
            m = frame.Activity == label
            ax.scatter(frame.UMAP1[m], frame.UMAP2[m], s=9, alpha=0.8,
                       c=colour, label=name, linewidths=0)
        ax.set_xlabel("UMAP-1", **BI)
        ax.set_ylabel("UMAP-2", **BI)
        ax.set_title(SPECIES[pathogen], fontstyle="italic", fontweight="bold")
        ax.legend(frameon=False, loc="best", fontsize=6.5)
        save(fig, f"umap_{pathogen}.png", smallest_pt=6.5, figdir=FIGURES_DIR)
        print(f"    {len(frame)} peptides projected")

    pd.concat(frames, ignore_index=True).to_csv(
        f"{RESULTS_DIR}/umap_coordinates.csv", index=False)
    print(f"\ncoordinates written to {RESULTS_DIR}/umap_coordinates.csv")
    print(f"parameters: n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST}, "
          f"metric={METRIC}, random_state={RANDOM_STATE}")


if __name__ == "__main__":
    main()
