import pandas as pd
import matplotlib.pyplot as plt

from experiments.london_data import RESULTS, ROOT, load_london
from graph_vpint.analysis import summarise
from graph_vpint.masks import load_masks

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
GREY, LIGHT = "#52514e", "#c3c2b7"

METHODS = {
    "SD same_road k=2": ("Graph VPint SD, same-road graph", BLUE, "-"),
    "WP-additive same_road k=2": ("Graph VPint WP-additive, same-road graph", ORANGE, "-"),
    "SD symmetric k=8": ("Graph VPint SD, 8 nearest (straight line)", AQUA, "-"),
    "same-road mean": ("same-road mean", VIOLET, "--"),
    "feature alone": ("feature alone (category average)", RED, "--"),
    "kriging + feature": ("kriging + feature", YELLOW, "--"),
    "kriging": ("kriging", MAGENTA, "--"),
    "IDW": ("IDW", GREEN, "--")
}

OUT = RESULTS / "figures"


def style(ax, title):
    """Shared look of the panels."""
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("missing count points (%)")
    ax.set_xticks([20, 50, 80])
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def figure_mae(runs):
    """MAE against % missing for every method, random gaps (left) and clustered gaps (right)."""
    table = summarise(runs, by=("mask_type", "method", "missing")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, mask_type in zip(axes, ("random", "clustered")):
        for method, (label, colour, line) in METHODS.items():
            rows = table[(table["mask_type"] == mask_type) & (table["method"] == method)].sort_values("missing")
            ax.errorbar(100 * rows["missing"], rows["mae"], yerr=rows["mae_sd"], label=label, color=colour, linestyle=line, marker="o" if line == "-" else "s", markersize=6, linewidth=2, capsize=3, elinewidth=1)
        style(ax, f"{mask_type.capitalize()} gaps")
    axes[0].set_ylabel("MAE (log traffic), mean ± sd over 10 masks")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    return fig


def figure_masks(df, masks):
    """Where the hidden points are: one random and one clustered mask at 50% missing."""
    coords = df[["easting", "northing"]].to_numpy(dtype=float) / 1000
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mask_type in zip(axes, ("random", "clustered")):
        known = next(m["known"] for m in masks if m["mask_type"] == mask_type and m["missing"] == 0.5 and m["seed"] == 0)
        ax.scatter(coords[known, 0], coords[known, 1], s=10, color=LIGHT, label=f"known ({known.sum()})")
        ax.scatter(coords[~known, 0], coords[~known, 1], s=14, color=BLUE, label=f"hidden ({(~known).sum()})")
        ax.set_title(f"{mask_type.capitalize()} gaps, 50% missing", loc="left", fontsize=11)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    return fig


def main():
    """Make the figures from results/shared_runs.csv and the shared masks."""
    runs = pd.read_csv(RESULTS / "shared_runs.csv")
    masks, _ = load_masks(ROOT / "masks" / "london_2024.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    figure_mae(runs).savefig(OUT / "shared_masks_mae.png", dpi=150, bbox_inches="tight")
    figure_masks(load_london(), masks).savefig(OUT / "shared_masks_examples.png", dpi=150, bbox_inches="tight")
    print(f"Saved {OUT / 'shared_masks_mae.png'} and {OUT / 'shared_masks_examples.png'}")


if __name__ == "__main__":
    main()
