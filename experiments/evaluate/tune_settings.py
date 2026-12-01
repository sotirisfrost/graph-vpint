import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from baselines import idw, ordinary_kriging, tune_idw_power
from experiments.prepare.london_data import RESULTS, ROOT, UNNAMED_ROADS, category_mean_feature, load_london, osm_features
from experiments.prepare.make_masks import FRACTIONS, WALK_K, WALK_LENGTH
from experiments.evaluate.run_shared_masks import OSM_FOREST, OSM_RADIUS, TOL, road_aware, sd, wp_additive
from graph_vpint.graphs import combine_graphs, knn_graph, same_road_graph
from graph_vpint.masks import check_masks, load_masks, make_masks, save_masks
from graph_vpint.priors import fitted_prior, group_mean_prior

TUNING_SEEDS = range(100, 110) # different random seeds for tuning masks
TUNING_MASKS = ROOT / "masks" / "tuning.npz"
OUT = RESULTS / "tuning"
ROAD_KS = (1, 2, 3, 4, 1000) # 1000 -> every point on same road
LINK_KS = (0, 2, 4) # straight-line links added to road graph (0 -> road graph only)
KNN_KS = (4, 8, 16) # straight-line k-nearest neighbours for SD and IDW
VARIOGRAMS = ("spherical", "exponential", "gaussian") # variogram models for kriging and kriging + feature
OSM_RADII = (250, 500, 1000) # neighbourhood radius of the OSM features (Sude, notebook 03)


def tuning_masks(df, walk_graph):
    """Random and clustered tuning masks with seeds 100 to 109 (made once, then loaded)."""
    ids = df["count_point_id"].to_numpy()
    if not TUNING_MASKS.exists():
        masks = make_masks(walk_graph, FRACTIONS, TUNING_SEEDS, WALK_LENGTH)
        check_masks(masks, len(df))
        save_masks(TUNING_MASKS, masks, ids)
    masks, mask_ids = load_masks(TUNING_MASKS)
    if not np.array_equal(mask_ids, ids):
        raise ValueError("tuning mask ids do not match the order of the London table")
    return masks


def road_graph(coords, road_names, road_k, link_k):
    """Same-road graph with road_k neighbours, plus link_k straight-line neighbours if link_k > 0."""
    road = same_road_graph(coords, road_names, road_k)
    return road if link_k == 0 else combine_graphs(road, knn_graph(coords, link_k, "symmetric"))


def families(df):
    """Family name -> list of (method, setting, function (y_known, known, seed) -> estimates)."""
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    categories = df["road_category"].astype(str).to_numpy()
    feature = category_mean_feature(categories)
    road_prior = group_mean_prior(road_names, categories)
    unnamed = np.isin(road_names, UNNAMED_ROADS)
    road = {(rk, lk): road_graph(coords, road_names, rk, lk) for rk in ROAD_KS for lk in LINK_KS}
    knn = {(k, mode): knn_graph(coords, k, mode) for k in KNN_KS for mode in ("symmetric", "mutual")}
    forests = {r: fitted_prior(osm_features(df, r), lambda: RandomForestRegressor(**OSM_FOREST)) for r in OSM_RADII}
    return {
        "sd_road": [("SD road graph", f"road k={rk}, links k={lk}", lambda y, known, seed, adj=adj: sd(adj, y, known, seed)[0]) for (rk, lk), adj in road.items()],
        "wp_road": [("WP-additive road graph", f"road k={rk}, links k={lk}", lambda y, known, seed, adj=adj: wp_additive(adj, y, known, seed, road_prior)[0]) for (rk, lk), adj in road.items()],
        "ra_road": [("road-aware road graph", f"road k={rk}, links k={lk}", lambda y, known, seed, adj=adj: road_aware(adj, y, known, seed, road_prior, unnamed)[0]) for (rk, lk), adj in road.items()],
        "sd_knn": [("SD straight-line graph", f"{mode} k={k}", lambda y, known, seed, adj=adj: sd(adj, y, known, seed)[0]) for (k, mode), adj in knn.items()],
        "idw": [("IDW", f"k={k}", lambda y, known, seed, k=k: idw(coords, y, known, power=tune_idw_power(coords, y, known, k=k, seed=seed), k=k)) for k in KNN_KS],
        "kriging": [("kriging", f"variogram={v}", lambda y, known, seed, v=v: ordinary_kriging(coords, y, known, variogram_model=v)) for v in VARIOGRAMS]
        + [("kriging + feature", f"variogram={v}", lambda y, known, seed, v=v: ordinary_kriging(coords, y, known, variogram_model=v, trend=feature(known, y))) for v in VARIOGRAMS],
        "osm_forest": [("OSM forest", f"radius={r} m", lambda y, known, seed, f=f: np.where(known, y, f(known, y))) for r, f in forests.items()],
        "ra_osm": [("road-aware OSM prior", f"road k={rk}, radius={OSM_RADIUS} m", lambda y, known, seed, adj=road[(rk, 0)]: road_aware(adj, y, known, seed, forests[OSM_RADIUS], unnamed)[0]) for rk in ROAD_KS]
    }


def run(family):
    """Every setting of one family on every tuning mask saved to results/results_637/tuning/<family>.csv."""
    df = load_london(log_scale=True)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    masks = tuning_masks(df, knn_graph(coords, WALK_K, "symmetric"))
    settings = families(df)[family]

    rows = []
    for mask in masks:
        known, hidden = mask["known"], ~mask["known"]
        y_known = np.where(known, y, np.nan)
        for method, setting, predict in settings:
            estimates = predict(y_known, known, mask["seed"])
            if not np.all(np.isfinite(estimates[hidden])):
                raise ValueError(f"{method} ({setting}) gave non-finite estimates")
            error = estimates[hidden] - y[hidden]
            rows.append({"mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"], "method": method, "setting": setting, "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{family}.csv", index=False)
    print(f"Saved {len(rows)} runs to {OUT / f'{family}.csv'}")


def summary():
    """Mean MAE of every setting over the 60 tuning masks, and per mask type and missing share."""
    results = pd.concat([pd.read_csv(path) for path in sorted(OUT.glob("*.csv"))], ignore_index=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    table = results.pivot_table(index=["method", "setting"], columns=["mask_type", "missing"], values="mae").round(3)
    table["all"] = results.groupby(["method", "setting"])["mae"].mean().round(3)
    print(table.sort_values(["method", "all"]).to_string())
    best = table.reset_index().sort_values("all").groupby("method").head(1)[["method", "setting", "all"]]
    print("\nBest setting per method (lowest mean MAE over all 60 tuning masks):")
    print(best.to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1]) if len(sys.argv) > 1 else summary()
