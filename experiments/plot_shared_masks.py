import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from graph_vpint.masks import load_masks
from graph_vpint.analysis import summarise
from experiments.prepare.london_data import load_london
from experiments.evaluate.run_shared_masks import POINT_SETS
from experiments.export_tables import rq2_runs

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
GREY, LIGHT, BROWN = "#52514e", "#c3c2b7", "#8c6d31"

METHODS = {
    "road-aware OSM prior": ("Graph VPint road-aware, OSM prior (ours)", BLUE, "-"),
    "road-aware road graph": ("Graph VPint road-aware, road prior (ours)", BROWN, "-"),
    "SD road graph": ("Graph VPint SD, road graph (ours)", AQUA, "-"),
    "WP-additive road graph": ("Graph VPint WP-additive, road graph (ours)", ORANGE, "-"),
    "SD straight-line graph": ("Graph VPint SD, 16 nearest (ours)", VIOLET, "-"),
    "same-road mean": ("same-road mean", MAGENTA, "--"),
    "feature alone": ("feature alone (category average)", RED, "--"),
    "kriging + feature": ("kriging + feature", YELLOW, "--"),
    "OSM forest": ("OSM forest (no propagation)", GREEN, "--"),
    "IDW": ("IDW", GREY, "--")
}

GRAPHS = {f"{mode} k={k}": (colour, line) for k, colour in ((4, GREEN), (8, YELLOW), (16, VIOLET)) for mode, line in (("symmetric", "-"), ("mutual", "--"))}
ABLATION = {"WP-additive on SD graph": "WP-additive", "road-aware on SD graph": "road-aware"}

def style(ax, title):
    """Shared look of the panels."""
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("missing count points (%)")
    ax.set_xticks([20, 50, 80])
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def figure_mae(runs, metric="mae"):
    """MAE (log traffic, or vehicles per day with metric="mae_raw") against % missing for every method, random gaps (left) and clustered gaps (right)."""
    table = summarise(runs, by=("mask_type", "method", "missing"), metrics=(metric,)).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, mask_type in zip(axes, ("random", "clustered")):
        for method, (label, colour, line) in METHODS.items():
            rows = table[(table["mask_type"] == mask_type) & (table["method"] == method)].sort_values("missing")
            if len(rows):
                ax.errorbar(100 * rows["missing"], rows[metric], yerr=rows[f"{metric}_sd"], label=label, color=colour, linestyle=line, marker="o" if line == "-" else "s", markersize=6, linewidth=2, capsize=3, elinewidth=1)
        style(ax, f"{mask_type.capitalize()} gaps")
    axes[0].set_ylabel(f"MAE ({'vehicles per day' if metric == 'mae_raw' else 'log traffic'}), mean ± sd over 10 masks")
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


def figure_graphs(sensitivity):
    """RQ3: MAE of SD (top) and road-aware (bottom) on every straight-line graph and on the road graph, random and clustered gaps."""
    table = sensitivity.groupby(["rule", "graph", "mask_type", "missing"])["mae"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharey=True)
    for row, rule in zip(axes, ("SD", "road-aware")):
        for ax, mask_type in zip(row, ("random", "clustered")):
            for graph, (colour, line, width) in {**{g: (c, l, 1.5) for g, (c, l) in GRAPHS.items()}, "road graph": (BLUE, "-", 2.5)}.items():
                rows = table[(table["rule"] == rule) & (table["graph"] == graph) & (table["mask_type"] == mask_type)].sort_values("missing")
                ax.errorbar(100 * rows["missing"], rows["mean"], yerr=rows["std"], label=graph, color=colour, linestyle=line, marker="o", markersize=5, linewidth=width, capsize=3, elinewidth=1)
            style(ax, f"{rule}, {mask_type} gaps")
        row[0].set_ylabel("MAE (log traffic), mean ± sd over 10 masks")
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    return fig


def figure_unreachable(sensitivity):
    """RQ3: hidden points with no known point in their group, per graph (only the road graph and mutual k=4 have any)."""
    table = sensitivity[sensitivity["rule"] == "SD"].groupby(["graph", "missing"])["unreachable_hidden"].agg(["mean", "std"]).reset_index()
    hidden = sensitivity.groupby("missing")["n_test"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for graph, colour in (("road graph", BLUE), ("mutual k=4", GREEN)):
        rows = table[table["graph"] == graph].sort_values("missing")
        ax.errorbar(100 * rows["missing"], rows["mean"], yerr=rows["std"], label=f"{graph} ({sensitivity.loc[sensitivity['graph'] == graph, 'components'].iloc[0]} groups)", color=colour, marker="o", linewidth=2, capsize=3)
    ax.plot(100 * hidden.index, hidden.values, color=LIGHT, linestyle=":", label="all hidden points")
    style(ax, "Hidden points no known point can reach")
    ax.set_ylabel("points, mean ± sd over 20 masks")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def figure_wp_radius(wp_runs):
    """RQ1: spectral radius of every graph WP-MRP run (one dot per mask), coloured by whether it converged, road graph (left) and symmetric k=16 (right)."""
    variants = ["raw ratio unconstrained", "log ratio unconstrained", "raw ratio reciprocal", "log ratio reciprocal"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, graph in zip(axes, sorted(wp_runs["graph"].unique(), key=lambda g: g != "road graph")):
        for x, variant in enumerate(variants):
            part = wp_runs[wp_runs["method"] == f"WP-MRP {variant}, {graph}"]
            ax.scatter(x + np.linspace(-0.25, 0.25, len(part)), part["radius"], s=14, color=np.where(part["outcome"] == "tolerance", BLUE, ORANGE), zorder=3)
        ax.axhline(1.0, color=GREY, linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(variants)), [v.replace(" ratio ", " ratio\n") for v in variants])
        ax.set_title(f"WP-MRP, {graph}", loc="left", fontsize=11)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("spectral radius (log scale)")
    axes[0].scatter([], [], color=BLUE, label="converged")
    axes[0].scatter([], [], color=ORANGE, label="did not converge")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def figure_rq2(runs):
    """RQ2: raw MAE against % missing for SD-MRP on the kNN k=8 graph and four grids, next to the road graph, random gaps (left) and clustered gaps (right)."""
    lines = {"SD-MRP, grid 250 m": (YELLOW, "--"), "SD-MRP, grid 500 m": (MAGENTA, "--"), "SD-MRP, grid 1000 m": (RED, "--"), "SD-MRP, grid 2000 m": (GREY, "--"), "SD-MRP, kNN k=8 graph": (VIOLET, "-"), "Road-category mean": (LIGHT, ":"), "SD-MRP raw, road graph": (AQUA, "-"), "road-aware OSM prior": (BLUE, "-")}
    table = runs.groupby(["mask_type", "method", "missing"])["mae_raw"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, mask_type in zip(axes, ("random", "clustered")):
        for method, (colour, line) in lines.items():
            rows = table[(table["mask_type"] == mask_type) & (table["method"] == method)].sort_values("missing")
            if len(rows):
                ax.errorbar(100 * rows["missing"], rows["mean"], yerr=rows["std"], label=method, color=colour, linestyle=line, marker="o", markersize=5, linewidth=2, capsize=3, elinewidth=1)
        style(ax, f"{mask_type.capitalize()} gaps")
    axes[0].set_ylabel("MAE (vehicles per day), mean ± sd over 10 masks")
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


def main(point_set="637"):
    """Make the figures from shared_runs.csv, graph_sensitivity.csv (637 only) and the shared masks (point_set 637 or 709)."""
    measured_only, mask_file, results = POINT_SETS[point_set]
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(results / "shared_runs.csv")
    masks, _ = load_masks(mask_file)
    figures = {"shared_masks_mae.png": figure_mae(runs), "shared_masks_mae_vehicles_per_day.png": figure_mae(runs, "mae_raw"), "ablation_update_rule.png": figure_ablation(runs), "shared_masks_examples.png": figure_masks(load_london(measured_only=measured_only), masks)}
    if (results / "graph_sensitivity.csv").exists():
        sensitivity = pd.read_csv(results / "graph_sensitivity.csv")
        figures.update({"graph_sensitivity_mae.png": figure_graphs(sensitivity), "graph_unreachable.png": figure_unreachable(sensitivity)})
    if (results.parent / "rq2" / "sd_mrp.csv").exists() and point_set == "637":
        figures["rq2_graph_vs_grid.png"] = figure_rq2(rq2_runs(results))
    if (results / "wp_mrp_runs.csv").exists():
        figures["wp_mrp_radius.png"] = figure_wp_radius(pd.read_csv(results / "wp_mrp_runs.csv"))
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=150, bbox_inches="tight")
    print(f"Saved {', '.join(figures)} to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
