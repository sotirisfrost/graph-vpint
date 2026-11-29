import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from graph_vpint.masks import load_masks
from graph_vpint.analysis import summarise
from experiments.prepare.london_data import RESULTS, ROOT, load_london

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
GREY, LIGHT = "#52514e", "#c3c2b7"

METHODS = {
    "road-aware road graph": ("Graph VPint road-aware, road graph (ours)", BLUE, "-"),
    "SD road graph": ("Graph VPint SD, road graph (ours)", AQUA, "-"),
    "WP-additive road graph": ("Graph VPint WP-additive, road graph (ours)", ORANGE, "-"),
    "SD straight-line graph": ("Graph VPint SD, 16 nearest (ours)", VIOLET, "-"),
    "same-road mean": ("same-road mean", MAGENTA, "--"),
    "feature alone": ("feature alone (category average)", RED, "--"),
    "kriging + feature": ("kriging + feature", YELLOW, "--"),
    "IDW": ("IDW", GREEN, "--")
}  # plain kriging is left out of the figure (8 colours at most): it sits with IDW and the straight-line graph, see shared_runs.csv
ABLATION = {"WP-additive on SD graph": "WP-additive", "road-aware on SD graph": "road-aware"}  # rules compared with SD on SD's graph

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


def figure_ablation(runs):
    """Ablation: each rule's MAE minus SD's on the same road graph, one dot per mask (below 0 = the rule is better than SD)."""
    wide = runs.pivot_table(index=["mask_type", "missing", "seed"], columns="method", values="mae")
    fig, axes = plt.subplots(len(ABLATION), 2, figsize=(12, 4.2 * len(ABLATION)), sharey=True)
    offset = np.linspace(-2.5, 2.5, 10)  # spread the 10 masks sideways so the dots do not overlap
    for row, (method, rule) in zip(axes, ABLATION.items()):
        difference = (wide[method] - wide["SD road graph"]).reset_index(name="difference")
        for ax, mask_type in zip(row, ("random", "clustered")):
            for missing, group in difference[difference["mask_type"] == mask_type].groupby("missing"):
                ax.scatter(100 * missing + offset[:len(group)], group["difference"], s=36, color=np.where(group["difference"] < 0, ORANGE, BLUE), zorder=3)
                ax.plot([100 * missing - 6, 100 * missing + 6], [group["difference"].mean()] * 2, color=GREY, linewidth=2)
            ax.axhline(0, color=GREY, linestyle="--", linewidth=1)
            style(ax, f"{rule} vs SD, {mask_type} gaps")
        row[0].set_ylabel(f"MAE of {rule} minus MAE of SD\n(same graph, below 0 = {rule} better)")
    axes[0, 0].scatter([], [], color=ORANGE, label="the rule is better than SD on this mask")
    axes[0, 0].scatter([], [], color=BLUE, label="SD is better on this mask")
    axes[0, 0].plot([], [], color=GREY, linewidth=2, label="mean over 10 masks")
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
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
    figure_ablation(runs).savefig(OUT / "ablation_update_rule.png", dpi=150, bbox_inches="tight")
    figure_masks(load_london(), masks).savefig(OUT / "shared_masks_examples.png", dpi=150, bbox_inches="tight")
    print(f"Saved shared_masks_mae.png, ablation_update_rule.png and shared_masks_examples.png to {OUT}")


if __name__ == "__main__":
    main()
