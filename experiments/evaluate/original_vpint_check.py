import numpy as np
import pandas as pd
import scipy.sparse as sp
from VPint.SD_MRP import SD_SMRP
from VPint.WP_MRP import WP_SMRP

from graph_vpint.masks import random_mask
from graph_vpint.graphs import grid_graph
from graph_vpint.propagation import propagate
from experiments.prepare.london_data import RESULTS

OUT = RESULTS / "original_vpint_check.csv"
SQUARE = (10, 20, 30, 50) # square grids (original VPint only runs on square grids, ours -> any rectangular grid)
CASES = ((0.3, 0.9), (0.5, 0.9), (0.8, 0.95), (0.5, 1.0)) # share of hidden cells, gamma for SD-MRP
RECTANGULAR = ((10, 15), (43, 56)) # 43x56 = London at 1 km cells
FIXED_ITERATIONS = (1, 5, 20) # fixed number of iterations for SD-MRP and WP-MRP (check if it matches original output exactly)


class RatioModel:
    """Stand-in for the original's trained weight model: predicts the exact feature ratio f_i / f_j (same rule as feature_ratios)."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        X = np.atleast_2d(X)
        d = X.shape[1] // 2
        return np.mean(X[:, d:] / np.where(X[:, :d] == 0, 0.01, X[:, :d]), axis=1)


def field(height, width, seed):
    """Smooth positive values (like traffic) and a noisy feature layer that follows them."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:height, 0:width]
    values = 50 + 20 * np.sin(rows / 4 + seed) + 15 * np.cos(cols / 5) + rng.normal(0, 2, (height, width))
    return values, values * rng.uniform(0.8, 1.2, (height, width))


def feature_ratios(adj, feature):
    """WP-MRP multipliers gamma_ij = f_i / f_j on every edge (zeros in f_j replaced by 0.01, as in the original)."""
    rows, cols = adj.nonzero()
    return sp.csr_matrix((feature[rows] / np.where(feature[cols] == 0, 0.01, feature[cols]), (rows, cols)), shape=adj.shape)


def compare(rule, height, width, missing, gamma, seed, iterations=-1):
    """Run the original VPint and our propagate on the same masked grid, return the largest difference and both iteration counts."""
    values, feature = field(height, width, seed)
    known = random_mask(height * width, missing, seed=seed + 100).reshape(height, width)
    grid = np.where(known, values, np.nan)
    adj = grid_graph(height, width)
    fixed = iterations > 0
    try:
        if rule == "SD-MRP":
            model = SD_SMRP(grid.copy(), gamma=gamma)
            original = model.run(iterations=iterations) if fixed else model.run(track_delta=True)
        else:
            model = WP_SMRP(grid.copy(), feature, model=RatioModel())
            original = model.run(iterations=iterations, method="predict") if fixed else model.run(method="predict", track_delta=True)
    except ValueError as error:
        original = error
    weights = gamma if rule == "SD-MRP" else feature_ratios(adj, feature.ravel())
    ours = propagate(adj, grid.ravel(), known.ravel(), gamma=weights, tol=-1.0 if fixed else 1e-4, max_iterations=iterations if fixed else 10000)
    row = {"rule": rule, "grid": f"{height} x {width}", "hidden": missing, "gamma": gamma if rule == "SD-MRP" else "feature ratios", "seed": seed, "iterations": f"fixed {iterations}" if fixed else "until tolerance 1e-4", "ours_iterations": ours.n_iterations}
    if isinstance(original, ValueError):
        return {**row, "original": f"ValueError: {original}", "original_iterations": np.nan, "max_difference": np.nan}
    estimates, deltas = (original, None) if fixed else original
    return {**row, "original": "runs", "original_iterations": iterations if fixed else len(deltas), "max_difference": float(np.max(np.abs(estimates.ravel() - ours.estimates)))}


def main():
    """Our graph code against the pinned original VPint (SD-MRP and WP-MRP) on four-neighbour grids, plus rectangular grids the original cannot run."""
    rows = []
    for rule in ("SD-MRP", "WP-MRP"):
        cases = CASES if rule == "SD-MRP" else [(missing, None) for missing in dict.fromkeys(m for m, _ in CASES)]
        for seed, size in enumerate(SQUARE):
            for missing, gamma in cases:
                rows.append(compare(rule, size, size, missing, gamma, seed))
        rows += [compare(rule, 20, 20, 0.6, 0.9, 7, iterations) for iterations in FIXED_ITERATIONS]
        rows += [compare(rule, h, w, 0.5, 0.9, 11) for h, w in RECTANGULAR]
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print(table.to_string(index=False))
    square = table[table["original"] == "runs"]
    same_count = (square["original_iterations"] == square["ours_iterations"]).all()
    print(f"\nWhere the original runs ({len(square)} runs): largest difference {square['max_difference'].max():.1e}, same number of iterations in every run: {same_count}")
    print(f"Rectangular grids: the original fails in {(table['original'] != 'runs').sum()} of {len(RECTANGULAR) * 2} runs, ours runs in all of them (the original computes the boundary neighbour counts with vectors of the wrong length when height != width)")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
