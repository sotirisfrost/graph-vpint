import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments.prepare.london_data import RESULTS, UNNAMED_ROADS, load_london
from experiments.evaluate.run_shared_masks import MASKS, ROAD_AWARE_SHRINKS, TOL, build_graphs
from graph_vpint.convergence import predict_convergence, predict_convergence_anchored, predict_convergence_with_prior
from graph_vpint.graphs import grid_graph
from graph_vpint.masks import load_masks, random_mask
from graph_vpint.priors import group_mean_prior
from graph_vpint.propagation import propagate, propagate_anchored, propagate_with_prior
from graph_vpint.tuning import tune_gamma, tune_shrink

GRID_SIZE = 30 # grid size for synthetic convergence check
GRID_SEEDS = range(5) # random seeds for synthetic convergence check
GAMMAS = (0.5, 0.9, 1.0, 1.05, 1.1, 1.2, 1.5) # fixed SD multipliers, some on purpose above 1
LAMBDAS = (0.0, 0.3, 3.0) # fixed road-aware prior strengths on the grid
LONDON_GAMMAS = (0.9, 1.0, 1.05, 1.2) # fixed SD multipliers for London
MAX_ITERATIONS = 10000 # maximum iterations for convergence check
OUT = RESULTS / "convergence_check.csv"
FIGURE = RESULTS / "figures" / "convergence_check.png"


def row(setting, rule, value, radius, settles, result, **extra):
    """One run: predicted (radius < 1) against what the run did."""
    return {"setting": setting, "rule": rule, "value": value, "radius": radius, "predicted": settles, "converged": result.converged, "outcome": result.stop_reason, "iterations": result.n_iterations, **extra}


def synthetic():
    """Controlled check: smooth field on a square grid, half the cells hidden, SD with fixed gamma and road-aware with fixed lambda."""
    adj = grid_graph(GRID_SIZE, GRID_SIZE)
    rr, cc = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE] / GRID_SIZE
    y = (5 + np.sin(3 * rr) + np.cos(2 * cc)).ravel()
    rows = []
    for seed in GRID_SEEDS:
        known = random_mask(y.size, 0.5, seed=seed)
        for gamma in GAMMAS:
            rows.append(row("grid", "SD", gamma, *predict_convergence(adj, known, gamma), propagate(adj, y, known, gamma=gamma, max_iterations=MAX_ITERATIONS), seed=seed))
        prior = np.full(y.size, y[known].mean())
        for lam in LAMBDAS:
            rows.append(row("grid", "road-aware", lam, *predict_convergence_anchored(adj, known, lam), propagate_anchored(adj, y, known, prior, lam, max_iterations=MAX_ITERATIONS), seed=seed))
    return rows


def london():
    """The 60 test masks: SD with fixed gamma (some above 1), then SD, WP-additive and road-aware with the settings tuned as in run_shared_masks."""
    df = load_london(log_scale=True)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    categories = df["road_category"].astype(str).to_numpy()
    graphs = build_graphs(coords, road_names)
    prior_function = group_mean_prior(road_names, categories)
    shrink_for = lambda pair: np.where(np.isin(road_names, UNNAMED_ROADS), pair[1], pair[0])
    masks, _ = load_masks(MASKS)

    rows = []
    for mask in masks:
        known, seed = mask["known"], mask["seed"]
        y_known = np.where(known, y, np.nan)
        info = {"mask_type": mask["mask_type"], "missing": mask["missing"], "seed": seed}
        for gamma in LONDON_GAMMAS:
            rows.append(row("London fixed", "SD", gamma, *predict_convergence(graphs["sd_road"], known, gamma), propagate(graphs["sd_road"], y_known, known, gamma=gamma, tol=TOL, max_iterations=MAX_ITERATIONS), **info))
        prior = prior_function(known, y_known)
        gamma = tune_gamma(graphs["sd_road"], y_known, known, seed=seed, tol=TOL).best
        rows.append(row("London tuned", "SD", gamma, *predict_convergence(graphs["sd_road"], known, gamma), propagate(graphs["sd_road"], y_known, known, gamma=gamma, tol=TOL), **info))
        shrink = tune_shrink(graphs["wp_road"], y_known, known, prior_function, seed=seed, tol=TOL).best
        rows.append(row("London tuned", "WP-additive", shrink, *predict_convergence_with_prior(graphs["wp_road"], known, shrink), propagate_with_prior(graphs["wp_road"], y_known, known, prior, shrink, tol=TOL), **info))
        pair = tune_shrink(graphs["ra_road"], y_known, known, prior_function, candidates=ROAD_AWARE_SHRINKS, seed=seed, shrink_for=shrink_for, anchored=True, tol=TOL).best
        rows.append(row("London tuned", "road-aware", str(pair), *predict_convergence_anchored(graphs["ra_road"], known, shrink_for(pair)), propagate_anchored(graphs["ra_road"], y_known, known, prior, shrink_for(pair), tol=TOL), **info))
    return rows


def summary(runs):
    """How often radius<1 predicted convergence, radius and iterations per rule, and the tuned road-aware strengths."""
    pd.set_option("display.width", 200)
    runs = runs.assign(correct=runs["predicted"] == runs["converged"])
    table = runs.groupby(["setting", "rule", "value"]).agg(runs=("correct", "size"), radius=("radius", "mean"), radius_max=("radius", "max"), converged=("converged", "mean"), iterations=("iterations", "median"), correct=("correct", "mean")).round(3)
    print(table.to_string())
    print(f"\nRadius < 1 predicted the outcome correctly in {runs['correct'].sum()} of {len(runs)} runs")
    tuned = runs[(runs["setting"] == "London tuned") & (runs["rule"] == "road-aware")]
    print("\nTuned road-aware (lambda named, lambda U/C), number of masks:")
    print(tuned.groupby(["missing", "value"]).size().unstack(fill_value=0).T.to_string())


def plot(runs):
    """Spectral radius of every run, coloured by whether it converged."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, setting in zip(axes, ("grid", "London fixed")):
        part = runs[(runs["setting"] == setting) & (runs["rule"] == "SD")]
        ax.scatter(part["value"], part["radius"], c=np.where(part["converged"], "#2a78d6", "#eb6834"), s=30)
        ax.axhline(1.0, color="#52514e", linestyle="--", linewidth=1)
        ax.set(xlabel="gamma", ylabel="spectral radius", title=f"SD, {'30 x 30 grid' if setting == 'grid' else 'London road graph, 60 test masks'}")
        ax.grid(alpha=0.3)
    axes[0].scatter([], [], c="#2a78d6", label="converged")
    axes[0].scatter([], [], c="#eb6834", label="did not converge")
    axes[0].legend()
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)


def main():
    """Run both checks (or only print the summary with `summary`)."""
    if sys.argv[1:] != ["summary"]:
        pd.DataFrame(synthetic() + london()).to_csv(OUT, index=False)
    runs = pd.read_csv(OUT)
    summary(runs)
    plot(runs)
    print(f"\nSaved {OUT} and {FIGURE}")


if __name__ == "__main__":
    main()
