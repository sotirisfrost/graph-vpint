import time
import numpy as np
import pandas as pd

from baselines import idw, ordinary_kriging, same_road_mean, tune_idw_power
from experiments.prepare.london_data import RESULTS, ROOT, category_mean_feature, load_london
from graph_vpint.analysis import holm, paired_test, summarise
from graph_vpint.diagnostics import graph_report
from graph_vpint.graphs import combine_graphs, knn_graph, same_road_graph
from graph_vpint.masks import load_masks
from graph_vpint.priors import group_mean_prior
from graph_vpint.propagation import propagate, propagate_with_prior
from graph_vpint.tuning import tune_gamma, tune_shrink

TOL = 1e-7
MASKS = ROOT / "masks" / "london_2024.npz"
OUT_PREDICTIONS = RESULTS / "shared_predictions.csv"
OUT_RUNS = RESULTS / "shared_runs.csv"
OUT_TESTS = RESULTS / "shared_tests.csv"
BASELINES = ("feature alone", "IDW", "kriging", "same-road mean", "kriging + feature")

# tuning settings (shared masks)
SD_ROAD_K = 4 # same road neighbours for SD, WP-additive
WP_ROAD_K, WP_LINK_K = 4, 2 # neighbours on same road + straight-line links
STRAIGHT_K = 16 # symmetric nearest-neighbour graph
IDW_K = 16
VARIOGRAM = "spherical"

# paired tests (each method vs every baseline and update rules compared on same graph)
COMPARISONS = [("SD road graph", b) for b in BASELINES] + [("WP-additive road graph", b) for b in BASELINES] + [("WP-additive on SD graph", "SD road graph")]


def sd(adj, y_known, known, seed):
    """SD-MRP with gamma tuned on the known points."""
    gamma = tune_gamma(adj, y_known, known, seed=seed, tol=TOL).best
    result = propagate(adj, y_known, known, gamma=gamma, tol=TOL)
    return result.estimates, result.stop_reason, result.n_iterations


def wp_additive(adj, y_known, known, seed, prior_function):
    """WP-additive with shrink tuned on the known points."""
    shrink = tune_shrink(adj, y_known, known, prior_function, seed=seed, tol=TOL).best
    result = propagate_with_prior(adj, y_known, known, prior_function(known, y_known), shrink, tol=TOL)
    return result.estimates, result.stop_reason, result.n_iterations


def build_graphs(coords, road_names):
    """The graphs with the tuned settings: road graph for SD, road graph plus links for WP-additive, straight-line graph."""
    road = same_road_graph(coords, road_names, SD_ROAD_K)
    wp_road = combine_graphs(same_road_graph(coords, road_names, WP_ROAD_K), knn_graph(coords, WP_LINK_K, "symmetric"))
    return {"sd_road": road, "wp_road": wp_road, "straight": knn_graph(coords, STRAIGHT_K, "symmetric")}


def methods(coords, road_names, categories, graphs):
    """Name -> function (y_known, known, seed) -> (estimates, outcome, iterations) for every method we compare."""
    feature = category_mean_feature(categories)
    road_prior = group_mean_prior(road_names, categories)
    baseline = lambda estimates: (estimates, "baseline", 0)
    return {
        "SD road graph": lambda y, known, seed: sd(graphs["sd_road"], y, known, seed),
        "WP-additive road graph": lambda y, known, seed: wp_additive(graphs["wp_road"], y, known, seed, road_prior),
        "WP-additive on SD graph": lambda y, known, seed: wp_additive(graphs["sd_road"], y, known, seed, road_prior),
        "SD straight-line graph": lambda y, known, seed: sd(graphs["straight"], y, known, seed),
        "feature alone": lambda y, known, seed: baseline(np.where(known, y, feature(known, y))),
        "IDW": lambda y, known, seed: baseline(idw(coords, y, known, power=tune_idw_power(coords, y, known, k=IDW_K, seed=seed), k=IDW_K)),
        "kriging": lambda y, known, seed: baseline(ordinary_kriging(coords, y, known, variogram_model=VARIOGRAM)),
        "same-road mean": lambda y, known, seed: baseline(same_road_mean(road_names, y, known, fallback=feature(known, y))),
        "kriging + feature": lambda y, known, seed: baseline(ordinary_kriging(coords, y, known, variogram_model=VARIOGRAM, trend=feature(known, y)))
    }


def main():
    """Run Graph VPint and the baselines on all shared masks, save every prediction, the errors per run and the paired tests."""
    df = load_london(log_scale=True)
    ids = df["count_point_id"].to_numpy()
    masks, mask_ids = load_masks(MASKS)
    if not np.array_equal(mask_ids, ids):
        raise ValueError("mask ids do not match the order of the London table")

    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    graphs = build_graphs(coords, road_names)
    to_run = methods(coords, road_names, df["road_category"].astype(str).to_numpy(), graphs)

    predictions, runs = [], []
    start = time.perf_counter()
    for i, mask in enumerate(masks):
        known, labels = mask["known"], {"mask_index": i, "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"]}
        hidden = ~known
        y_known = np.where(known, y, np.nan)
        unreachable = graph_report(graphs["sd_road"], known).unreachable_missing
        for name, method in to_run.items():
            estimates, outcome, iterations = method(y_known, known, mask["seed"])
            error = estimates[hidden] - y[hidden]
            runs.append({**labels, "method": name, "outcome": outcome, "iterations": iterations, "n_test": int(hidden.sum()), "unreachable_same_road": len(unreachable), "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))})
            predictions.append(pd.DataFrame({**labels, "method": name, "count_point_id": ids[hidden], "estimate": estimates[hidden], "observed": y[hidden]}))
        print(f"\r{i + 1}/{len(masks)} masks, {time.perf_counter() - start:.0f} s", end="", flush=True)
    print()

    runs = pd.DataFrame(runs)
    OUT_RUNS.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT_RUNS, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT_PREDICTIONS, index=False)

    pd.set_option("display.width", 200)
    print("Mean errors over the converged runs (log traffic):")
    print(summarise(runs, by=("mask_type", "missing", "method")).round(3).to_string())

    tests = []
    for mask_type, group in runs.groupby("mask_type", sort=False):
        for ours, baseline in COMPARISONS:
            table = paired_test(group, {"method": ours}, {"method": baseline})
            tests.append(table.assign(mask_type=mask_type, ours=ours, baseline=baseline))
    tests = pd.concat(tests, ignore_index=True)
    tests["p_holm"] = tests.groupby(["mask_type", "ours"])["p_value"].transform(holm)
    tests = tests[["mask_type", "missing", "ours", "baseline", "pairs", "mae_a", "mae_b", "difference", "a_better", "p_value", "p_holm"]]
    tests.to_csv(OUT_TESTS, index=False)
    print("\nPaired Wilcoxon tests over the 10 masks (negative difference = a is better, Holm-corrected within each method and mask type):")
    print(tests.round(4).to_string(index=False))
    print(f"\nSaved {OUT_RUNS}, {OUT_PREDICTIONS} and {OUT_TESTS}")


if __name__ == "__main__":
    main()
