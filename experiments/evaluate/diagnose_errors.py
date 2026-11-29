import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from graph_vpint.masks import load_masks
from experiments.evaluate.tune_settings import TUNING_MASKS
from experiments.prepare.london_data import RESULTS, UNNAMED_ROADS, load_london
from experiments.evaluate.run_shared_masks import build_graphs, methods

OUT = RESULTS / "diagnosis.csv"
COMPARED = ("SD road graph", "WP-additive on SD graph", "WP-additive road graph", "same-road mean")


def known_neighbours(adj, known):
    """Number of known neighbours of every point on the graph."""
    return np.asarray((adj != 0).astype(float) @ known.astype(float)).ravel().astype(int)


def reachable(adj, known):
    """True where a point's group on the graph contains at least one known point."""
    _, labels = connected_components(adj != 0, directed=False)
    return np.isin(labels, labels[known])


def run():
    """Error of every hidden point on the tuning masks, with what we know about the point."""
    df = load_london(log_scale=True)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    graphs = build_graphs(coords, road_names)
    to_run = {name: method for name, method in methods(coords, road_names, df["road_category"].astype(str).to_numpy(), graphs).items() if name in COMPARED}
    masks, _ = load_masks(TUNING_MASKS)

    tables = []
    for mask in masks:
        known, hidden = mask["known"], ~mask["known"]
        y_known = np.where(known, y, np.nan)
        table = pd.DataFrame({"mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"], "count_point_id": df["count_point_id"].to_numpy()[hidden], "road_category": df["road_category"].to_numpy()[hidden], "unnamed_road": np.isin(road_names, UNNAMED_ROADS)[hidden], "known_road_neighbours": known_neighbours(graphs["sd_road"], known)[hidden], "reachable": reachable(graphs["sd_road"], known)[hidden]})
        for name, method in to_run.items():
            table[name] = np.abs(method(y_known, known, mask["seed"])[0][hidden] - y[hidden])
        tables.append(table)
    errors = pd.concat(tables, ignore_index=True)
    errors.to_csv(OUT, index=False)
    return errors


def summary(errors):
    """Mean absolute error of each method, split by what we know about the hidden point."""
    pd.set_option("display.width", 200)
    errors = errors.assign(known_road_neighbours=errors["known_road_neighbours"].clip(upper=4).map(lambda k: "4+" if k == 4 else str(k)))
    for by in (["known_road_neighbours"], ["reachable"], ["unnamed_road"], ["road_category"], ["missing", "known_road_neighbours"]):
        table = errors.groupby(by)[list(COMPARED)].mean().round(3)
        table.insert(0, "points", errors.groupby(by).size())
        table["SD - WP same graph"] = (table["SD road graph"] - table["WP-additive on SD graph"]).round(3)
        print(f"\nMean absolute error by {', '.join(by)} (tuning masks, all mask types):")
        print(table.to_string())


def main():
    """Run the diagnosis on the tuning masks and print the splits."""
    summary(run())
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
