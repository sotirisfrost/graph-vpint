import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from baselines import idw, ordinary_kriging, same_road_mean, tune_idw_power
from experiments.prepare.london_data import RESULTS, ROOT, UNNAMED_ROADS, category_mean_feature, load_london, osm_features
from graph_vpint.analysis import holm, paired_test, summarise
from graph_vpint.diagnostics import graph_report
from graph_vpint.graphs import combine_graphs, knn_graph, same_road_graph
from graph_vpint.masks import load_masks
from graph_vpint.priors import fitted_prior, group_mean_prior
from graph_vpint.propagation import propagate, propagate_anchored, propagate_with_prior
from graph_vpint.tuning import tune_gamma, tune_shrink

TOL = 1e-7
MASKS = ROOT / "masks" / "london_2024.npz"
POINT_SETS = {"637": (True, MASKS, RESULTS), "709": (False, ROOT / "results" / "results_709" / "masks" / "london_2024.npz", ROOT / "results" / "results_709")} # measured_only, masks, output folder
BASELINES = ("feature alone", "IDW", "kriging", "same-road mean", "kriging + feature", "OSM forest")
METRICS = ("mae", "mae_raw")  # paired tests on log traffic and on vehicles per day

# tuning settings (shared masks)
SD_ROAD_K = 4 # same road neighbours for SD, WP-additive
WP_ROAD_K, WP_LINK_K = 4, 2 # neighbours on same road + straight-line links
STRAIGHT_K = 16 # symmetric nearest-neighbour graph
IDW_K = 16 # nearest neighbours for IDW
VARIOGRAM = "spherical"
RA_ROAD_K, RA_LINK_K = 3, 0  # road-aware rule: 3 neighbours on the same road, no straight-line links (chosen on the tuning masks)

# OSM features (random forest on 24 features within OSM_RADIUS m plus the road category, trained on known points of each mask)
OSM_RADIUS = 250
OSM_FOREST = dict(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)
RA_OSM_ROAD_K = 1  # road-aware rule with the OSM forest as prior (chosen on the tuning masks: k=1 0.5415 vs k=3 0.5464, p = 0.026)

# road-aware rule (pull towards the prior on named roads, pull on "U"/"C" points) one pair chosen per mask on its known points (0 = plain SD)
ROAD_AWARE_SHRINKS = tuple((named, unnamed) for named in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0) for unnamed in (0.3, 1.0, 3.0, 10.0, 100.0))  # 3 and 10 added on named roads: with the OSM prior the tuning picked the old edge (1.0)

# paired tests (each method vs every baseline and update rules compared on same graph)
COMPARISONS = (
    [("SD road graph", b) for b in BASELINES] + [("WP-additive road graph", b) for b in BASELINES]
    + [("road-aware road graph", b) for b in BASELINES + ("SD road graph", "WP-additive road graph")]
    + [("road-aware OSM prior", b) for b in BASELINES + ("SD road graph", "WP-additive road graph", "road-aware road graph")]
    + [("WP-additive on SD graph", "SD road graph"), ("road-aware on SD graph", "SD road graph")]  # ablation: same graph, only the update rule differs
)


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


def road_aware(adj, y_known, known, seed, prior_function, unnamed):
    """Road-aware rule: SD on the raw values, pulled towards the road prior with one strength on named roads and another on "U"/"C" points (both tuned on the known points)."""
    shrink_for = lambda pair: np.where(unnamed, pair[1], pair[0])
    best = tune_shrink(adj, y_known, known, prior_function, candidates=ROAD_AWARE_SHRINKS, seed=seed, shrink_for=shrink_for, anchored=True, tol=TOL).best
    result = propagate_anchored(adj, y_known, known, prior_function(known, y_known), shrink_for(best), tol=TOL)
    return result.estimates, result.stop_reason, result.n_iterations


def build_graphs(coords, road_names):
    """The graphs with the tuned settings: road graph for SD, road graph plus links for WP-additive, the road-aware rule's graph, straight-line graph."""
    road = same_road_graph(coords, road_names, SD_ROAD_K)
    wp_road = combine_graphs(same_road_graph(coords, road_names, WP_ROAD_K), knn_graph(coords, WP_LINK_K, "symmetric"))
    ra_road = same_road_graph(coords, road_names, RA_ROAD_K)
    if RA_LINK_K:
        ra_road = combine_graphs(ra_road, knn_graph(coords, RA_LINK_K, "symmetric"))
    return {"sd_road": road, "wp_road": wp_road, "ra_road": ra_road, "ra_osm_road": same_road_graph(coords, road_names, RA_OSM_ROAD_K), "straight": knn_graph(coords, STRAIGHT_K, "symmetric")}


def methods(coords, road_names, categories, graphs, osm=None):
    """Name -> function (y_known, known, seed) -> (estimates, outcome, iterations) for every method we compare (the OSM methods only if osm features are given)."""
    feature = category_mean_feature(categories)
    road_prior = group_mean_prior(road_names, categories)
    unnamed = np.isin(road_names, UNNAMED_ROADS)
    baseline = lambda estimates: (estimates, "baseline", 0)
    to_run = {
        "SD road graph": lambda y, known, seed: sd(graphs["sd_road"], y, known, seed),
        "WP-additive road graph": lambda y, known, seed: wp_additive(graphs["wp_road"], y, known, seed, road_prior),
        "WP-additive on SD graph": lambda y, known, seed: wp_additive(graphs["sd_road"], y, known, seed, road_prior),
        "road-aware road graph": lambda y, known, seed: road_aware(graphs["ra_road"], y, known, seed, road_prior, unnamed),
        "road-aware on SD graph": lambda y, known, seed: road_aware(graphs["sd_road"], y, known, seed, road_prior, unnamed),
        "SD straight-line graph": lambda y, known, seed: sd(graphs["straight"], y, known, seed),
        "feature alone": lambda y, known, seed: baseline(np.where(known, y, feature(known, y))),
        "IDW": lambda y, known, seed: baseline(idw(coords, y, known, power=tune_idw_power(coords, y, known, k=IDW_K, seed=seed), k=IDW_K)),
        "kriging": lambda y, known, seed: baseline(ordinary_kriging(coords, y, known, variogram_model=VARIOGRAM)),
        "same-road mean": lambda y, known, seed: baseline(same_road_mean(road_names, y, known, fallback=feature(known, y))),
        "kriging + feature": lambda y, known, seed: baseline(ordinary_kriging(coords, y, known, variogram_model=VARIOGRAM, trend=feature(known, y)))
    }
    if osm is not None:
        forest = fitted_prior(osm, lambda: RandomForestRegressor(**OSM_FOREST))
        to_run["OSM forest"] = lambda y, known, seed: baseline(np.where(known, y, forest(known, y)))
        to_run["road-aware OSM prior"] = lambda y, known, seed: road_aware(graphs["ra_osm_road"], y, known, seed, forest, unnamed)
    return to_run


def main(point_set="637"):
    """Run Graph VPint and the baselines on all shared masks, save every prediction, the errors per run and the paired tests (point_set 637 or 709)."""
    measured_only, mask_file, out = POINT_SETS[point_set]
    out_runs, out_predictions, out_tests = out / "shared_runs.csv", out / "shared_predictions.csv", out / "shared_tests.csv"
    df = load_london(log_scale=True, measured_only=measured_only)
    ids = df["count_point_id"].to_numpy()
    masks, mask_ids = load_masks(mask_file)
    if not np.array_equal(mask_ids, ids):
        raise ValueError("mask ids do not match the order of the London table")

    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    graphs = build_graphs(coords, road_names)
    osm = osm_features(df, OSM_RADIUS) if measured_only else None  # OSM features exist for the 637 points only
    to_run = methods(coords, road_names, df["road_category"].astype(str).to_numpy(), graphs, osm)

    predictions, runs = [], []
    start = time.perf_counter()
    for i, mask in enumerate(masks):
        known, labels = mask["known"], {"mask_index": i, "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"]}
        hidden = ~known
        y_known = np.where(known, y, np.nan)
        unreachable = graph_report(graphs["sd_road"], known).unreachable_missing
        for name, method in to_run.items():
            estimates, outcome, iterations = method(y_known, known, mask["seed"])
            error, error_raw = estimates[hidden] - y[hidden], np.exp(estimates[hidden]) - np.exp(y[hidden])
            runs.append({**labels, "method": name, "outcome": outcome, "iterations": iterations, "n_test": int(hidden.sum()), "unreachable_same_road": len(unreachable), "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))), "mae_raw": float(np.mean(np.abs(error_raw))), "rmse_raw": float(np.sqrt(np.mean(error_raw ** 2)))})
            predictions.append(pd.DataFrame({**labels, "method": name, "count_point_id": ids[hidden], "estimate": estimates[hidden], "observed": y[hidden]}))
        print(f"\r{i + 1}/{len(masks)} masks, {time.perf_counter() - start:.0f} s", end="", flush=True)
    print()

    runs = pd.DataFrame(runs)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_runs, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out_predictions, index=False)

    pd.set_option("display.width", 200)
    print("Mean errors over the converged runs (log traffic, and vehicles per day as mae_raw / rmse_raw):")
    print(summarise(runs, by=("mask_type", "missing", "method"), metrics=("mae", "rmse", "mae_raw", "rmse_raw")).round(3).to_string())

    tests = []
    names = set(runs["method"])
    for mask_type, group in runs.groupby("mask_type", sort=False):
        for metric in METRICS:
            for ours, baseline in COMPARISONS:
                if ours in names and baseline in names:
                    table = paired_test(group, {"method": ours}, {"method": baseline}, metric=metric).rename(columns={f"{metric}_a": "value_a", f"{metric}_b": "value_b"})
                    tests.append(table.assign(mask_type=mask_type, metric=metric, ours=ours, baseline=baseline))
    tests = pd.concat(tests, ignore_index=True)
    tests["p_holm"] = tests.groupby(["mask_type", "missing", "metric", "ours"])["p_value"].transform(holm)
    tests = tests[["mask_type", "metric", "missing", "ours", "baseline", "pairs", "value_a", "value_b", "difference", "a_better", "p_value", "p_holm"]]
    tests.to_csv(out_tests, index=False)
    print("\nPaired Wilcoxon tests over the 10 masks (negative difference = a is better, Holm-corrected within each method, metric, mask type and missing share):")
    print(tests.round(4).to_string(index=False))
    print(f"\nSaved {out_runs}, {out_predictions} and {out_tests}")


if __name__ == "__main__":
    main(*sys.argv[1:])
