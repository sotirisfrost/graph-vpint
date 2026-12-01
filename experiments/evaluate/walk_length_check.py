import sys
import numpy as np
import pandas as pd

from experiments.prepare.london_data import load_london, osm_features
from experiments.evaluate.run_shared_masks import OSM_RADIUS, POINT_SETS, build_graphs, methods
from graph_vpint.graphs import knn_graph
from graph_vpint.masks import clustered_mask, hidden_neighbour_share

FRACTIONS = (0.2, 0.5, 0.8) # fractions of points to hide in clustered masks
SEEDS = range(10) # random seeds for masks
WALK_K = 8 # nearest neighbours for walk graph (clustered masks)
KEY_METHODS = ("road-aware OSM prior", "OSM forest", "road-aware road graph", "SD road graph", "WP-additive road graph", "same-road mean", "feature alone", "kriging + feature", "SD straight-line graph")


def run(walk_length, measured_only=True):
    """Clustered masks with one walk length, every method from run_shared_masks, one row per mask and method."""
    df = load_london(log_scale=True, measured_only=measured_only)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    walk_graph = knn_graph(coords, WALK_K, "symmetric")
    graphs = build_graphs(coords, road_names)
    osm = osm_features(df, OSM_RADIUS) if measured_only else None
    to_run = {name: method for name, method in methods(coords, road_names, df["road_category"].astype(str).to_numpy(), graphs, osm).items() if name in KEY_METHODS}

    rows = []
    for frac in FRACTIONS:
        for seed in SEEDS:
            known = clustered_mask(walk_graph, frac, walk_length, seed=seed)
            hidden = ~known
            y_known = np.where(known, y, np.nan)
            share = hidden_neighbour_share(walk_graph, known)
            for name, method in to_run.items():
                estimates, outcome, _ = method(y_known, known, seed)
                rows.append({"walk_length": walk_length, "missing": frac, "seed": seed, "method": name, "outcome": outcome, "hidden_neighbours": share, "mae": float(np.mean(np.abs(estimates[hidden] - y[hidden])))})
    return pd.DataFrame(rows)


def main():
    """Run one walk length per call (python -m experiments.evaluate.walk_length_check 5), then summarise everything saved so far (no walk length); add 709 at the end for all counted points."""
    args = sys.argv[1:]
    point_set = args.pop() if args and args[-1] == "709" else "637"
    measured_only, _, results_dir = POINT_SETS[point_set]
    out = results_dir / "walk_length_check.csv"
    if args:
        new = run(int(args[0]), measured_only)
        old = pd.read_csv(out) if out.exists() else pd.DataFrame()
        old = old[old["walk_length"] != new["walk_length"].iloc[0]] if len(old) else old
        pd.concat([old, new], ignore_index=True).to_csv(out, index=False)
        print(f"Saved walk length {args[0]} to {out}")
        return

    results = pd.read_csv(out)
    pd.set_option("display.width", 200)
    share = results.groupby(["walk_length", "missing"])["hidden_neighbours"].mean().unstack().round(2)
    print("Share of a hidden point's 8 nearest neighbours that are also hidden (random gaps: 0.20 / 0.50 / 0.80):")
    print(share)
    print("\nMAE (log traffic), mean over 10 masks:")
    print(results.pivot_table(index=["method"], columns=["walk_length", "missing"], values="mae").round(3).reindex([m for m in KEY_METHODS if m in set(results["method"])]))
    wide = results.pivot_table(index=["walk_length", "missing", "seed"], columns="method", values="mae")
    for method in [m for m in ("road-aware OSM prior", "road-aware road graph", "SD road graph", "WP-additive road graph") if m in wide]:
        wins = (wide[method] < wide["same-road mean"]).groupby(level=["walk_length", "missing"]).sum().unstack()
        print(f"\nMasks (of 10) where {method} beats the same-road mean:")
        print(wins)


if __name__ == "__main__":
    main()
