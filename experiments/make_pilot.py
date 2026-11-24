import numpy as np
import pandas as pd

from experiments.london_data import RESULTS, ROOT, load_london
from graph_vpint.diagnostics import graph_report
from graph_vpint.graphs import knn_graph, same_road_graph
from graph_vpint.masks import load_masks, save_masks
from graph_vpint.propagation import propagate
from graph_vpint.tuning import tune_gamma

TOL = 1e-7
MASKS = ROOT / "masks" / "london_2024.npz"
PILOT = {"mask_type": "random", "missing": 0.5, "seed": 0}
OUT_MASK = ROOT / "masks" / "pilot.npz"
OUT_PREDICTIONS = RESULTS / "pilot_predictions_graph.csv"


def predict_sd(adj, y_known, known, seed):
    """SD-MRP with gamma tuned on the known points only."""
    gamma = tune_gamma(adj, y_known, known, seed=seed, tol=TOL).best
    result = propagate(adj, y_known, known, gamma=gamma, tol=TOL)
    if not result.converged:
        raise ValueError(f"SD-MRP did not converge ({result.stop_reason})")
    return result.estimates, gamma


def main():
    """Save the pilot split and the graph SD-MRP predictions on it, for Sude's RQ2 comparison."""
    df = load_london(log_scale=True)
    ids = df["count_point_id"].to_numpy()
    masks, mask_ids = load_masks(MASKS)
    if not np.array_equal(mask_ids, ids):
        raise ValueError("mask ids do not match the order of the London table")

    index = [i for i, m in enumerate(masks) if all(m[key] == value for key, value in PILOT.items())]
    if len(index) != 1:
        raise ValueError(f"expected one mask matching {PILOT}, found {len(index)}")
    mask = masks[index[0]]
    save_masks(OUT_MASK, [mask], ids)

    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    known = mask["known"]
    hidden = ~known
    y_known = np.where(known, y, np.nan)
    graphs = {"SD same_road k=2": same_road_graph(coords, df["road_name"].to_numpy(), 2), "SD symmetric k=8": knn_graph(coords, 8, "symmetric")}

    tables = []
    for method, adj in graphs.items():
        estimates, gamma = predict_sd(adj, y_known, known, mask["seed"])
        reachable = np.ones(len(df), dtype=bool)
        reachable[graph_report(adj, known).unreachable_missing] = False
        tables.append(pd.DataFrame({"mask_index": index[0], "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"], "method": method, "count_point_id": ids[hidden], "estimate": estimates[hidden], "observed": y[hidden], "reachable": reachable[hidden]}))
        mae = np.mean(np.abs(estimates[hidden] - y[hidden]))
        print(f"{method}: gamma {gamma}, MAE {mae:.3f}, {int((~reachable[hidden]).sum())} hidden points no known point can reach")

    OUT_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUT_PREDICTIONS, index=False)
    print(f"\n{hidden.sum()} hidden of {len(df)} count points, values are log(all_motor_vehicles)")
    print(f"Saved {OUT_MASK} and {OUT_PREDICTIONS}")


if __name__ == "__main__":
    main()
