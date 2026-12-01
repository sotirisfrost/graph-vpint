import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from graph_vpint.masks import load_masks
from graph_vpint.propagation import propagate
from graph_vpint.stability import enforce_reciprocity
from graph_vpint.convergence import predict_convergence
from graph_vpint.graphs import knn_graph, same_road_graph
from experiments.prepare.london_data import OSM_FEATURES, RESULTS, load_london
from experiments.evaluate.run_shared_masks import MASKS, OSM_FOREST, SD_ROAD_K, STRAIGHT_K, TOL, sd
from graph_vpint.weight_learning import build_edge_features, build_gamma_matrix, build_regression_data, get_edges

WP_RADIUS = 500 # OSM buffer radius (same as grid features)
TARGETS = ("raw", "log") # regression target
MAX_ITERATIONS = 10000 # maximum iterations for WP-MRP propagation
MIN_TRAINING_EDGES = 10 # fewer directed known-known edges than this -> no model (failure)
OUT_RUNS = RESULTS / "wp_mrp_runs.csv"
OUT_PREDICTIONS = RESULTS / "wp_mrp_predictions.csv"


def graphs(coords, road_names):
    """The two graphs for RQ2: the road graph (uses road names) and the best straight-line graph from RQ3 (geometry only, like the grid)."""
    return {"road graph": same_road_graph(coords, road_names, SD_ROAD_K), f"symmetric k={STRAIGHT_K}": knn_graph(coords, STRAIGHT_K, "symmetric")}


def osm_matrix(df):
    """The 24 OSM features within WP_RADIUS m of every count point (Sude, notebook 03), in table order."""
    table = pd.read_csv(OSM_FEATURES / f"london_osm_features_{WP_RADIUS}m.csv").set_index("count_point_id").drop(columns="osm_coverage")
    return table.loc[df["count_point_id"]].to_numpy(dtype=float)


def wp_mrp(adj, X, y_known, known, target, seed):
    """Original multiplicative WP-MRP on raw traffic: a random forest learns gamma_ij from the OSM features of both ends (known-known edges only), then (estimates, outcome, iterations, radius) for the unconstrained and the reciprocal multipliers."""
    edges = get_edges(adj)
    X_train, t_train = build_regression_data(X, y_known, edges, known, target)
    if len(t_train) < MIN_TRAINING_EDGES:
        return {variant: (None, "too_few_training_edges", 0, np.nan) for variant in ("unconstrained", "reciprocal")}, len(t_train)
    model = RandomForestRegressor(**{**OSM_FOREST, "random_state": seed}).fit(X_train, t_train)
    gamma = build_gamma_matrix(adj, edges, model.predict(build_edge_features(X, edges)), target)
    runs = {}
    for variant, weights in (("unconstrained", gamma), ("reciprocal", enforce_reciprocity(adj, edges, gamma))):
        result = propagate(adj, y_known, known, gamma=weights, tol=TOL, max_iterations=MAX_ITERATIONS)
        runs[variant] = (result.estimates, result.stop_reason, result.n_iterations, predict_convergence(adj, known, weights)[0])
    return runs, len(t_train)


def main(missing_only=None):
    """Graph SD-MRP and WP-MRP on raw traffic for the RQ2 comparison with grid VPint, on the 60 shared masks (optional argument: one missing share, e.g. 0.5, for a quick check)."""
    df = load_london(log_scale=False)
    ids = df["count_point_id"].to_numpy()
    y = df["traffic"].to_numpy(dtype=float)
    masks, mask_ids = load_masks(MASKS)
    if not np.array_equal(mask_ids, ids):
        raise ValueError("mask ids do not match the order of the London table")
    if missing_only is not None:
        masks = [m for m in masks if m["missing"] == float(missing_only)]
    X = osm_matrix(df)
    to_run = graphs(df[["easting", "northing"]].to_numpy(dtype=float), df["road_name"].astype(str).to_numpy())

    runs, predictions, start = [], [], time.perf_counter()
    for i, mask in enumerate(masks):
        known, hidden = mask["known"], ~mask["known"]
        y_known = np.where(known, y, np.nan)
        labels = {"mask_index": i, "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"]}
        for graph, adj in to_run.items():
            estimates, outcome, iterations = sd(adj, y_known, known, mask["seed"])
            results = {f"SD-MRP raw, {graph}": (estimates, outcome, iterations, np.nan, np.nan)}
            for target in TARGETS:
                wp, n_train = wp_mrp(adj, X, y_known, known, target, mask["seed"])
                results.update({f"WP-MRP {target} ratio {variant}, {graph}": (*run, n_train) for variant, run in wp.items()})
            for method, (estimates, outcome, iterations, radius, n_train) in results.items():
                ok = estimates is not None and outcome == "tolerance" and np.all(np.isfinite(estimates[hidden])) and np.all(estimates[hidden] > 0)
                row = {**labels, "method": method, "graph": graph, "outcome": outcome, "iterations": iterations, "radius": radius, "n_training_edges": n_train, "n_test": int(hidden.sum())}
                if ok:
                    error_raw, error = estimates[hidden] - y[hidden], np.log(estimates[hidden]) - np.log(y[hidden])
                    row.update({"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))), "mae_raw": float(np.mean(np.abs(error_raw))), "rmse_raw": float(np.sqrt(np.mean(error_raw ** 2)))})
                    predictions.append(pd.DataFrame({**labels, "method": method, "count_point_id": ids[hidden], "estimate": np.log(estimates[hidden]), "observed": np.log(y[hidden])}))
                runs.append(row)
        print(f"\r{i + 1}/{len(masks)} masks, {time.perf_counter() - start:.0f} s", end="", flush=True)
    print()

    runs = pd.DataFrame(runs)
    if missing_only is None:
        runs.to_csv(OUT_RUNS, index=False)
        pd.concat(predictions, ignore_index=True).to_csv(OUT_PREDICTIONS, index=False)
    pd.set_option("display.width", 220)
    table = runs.groupby(["method", "missing"]).agg(runs=("outcome", "size"), converged=("outcome", lambda s: (s == "tolerance").mean()), radius_median=("radius", "median"), mae=("mae", "mean"), mae_raw=("mae_raw", "mean"), training_edges=("n_training_edges", "median"))
    print("Converged share, median spectral radius, errors over converged runs only (log traffic and vehicles per day):")
    print(table.round(3).to_string())
    print(f"\nSaved {OUT_RUNS} and {OUT_PREDICTIONS}" if missing_only is None else "\nQuick check only, nothing saved")


if __name__ == "__main__":
    main(*sys.argv[1:])
