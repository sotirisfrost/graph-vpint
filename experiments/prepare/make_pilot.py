import numpy as np
import pandas as pd

from experiments.evaluate.run_shared_masks import build_graphs, methods
from experiments.prepare.london_data import RESULTS, ROOT, load_london
from graph_vpint.diagnostics import graph_report
from graph_vpint.masks import load_masks, save_masks

MASKS = ROOT / "masks" / "london_2024.npz"
PILOT = {"mask_type": "random", "missing": 0.5, "seed": 0}
OUT_MASK = ROOT / "masks" / "pilot.npz"
OUT_PREDICTIONS = RESULTS / "pilot_predictions_graph.csv"
GRAPH_OF = {"SD road graph": "sd_road", "WP-additive road graph": "wp_road", "SD straight-line graph": "straight"}  # our methods and the graph each one uses (tuned settings from run_shared_masks)


def main():
    """Save the pilot split and our predictions on it with the tuned settings, for Sude's RQ2 comparison."""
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
    road_names = df["road_name"].astype(str).to_numpy()
    known, hidden = mask["known"], ~mask["known"]
    y_known = np.where(known, y, np.nan)
    graphs = build_graphs(coords, road_names)
    to_run = methods(coords, road_names, df["road_category"].astype(str).to_numpy(), graphs)

    tables = []
    for method, graph in GRAPH_OF.items():
        estimates, outcome, _ = to_run[method](y_known, known, mask["seed"])
        if outcome != "tolerance":
            raise ValueError(f"{method} did not converge ({outcome})")
        reachable = np.ones(len(df), dtype=bool)
        reachable[graph_report(graphs[graph], known).unreachable_missing] = False
        tables.append(pd.DataFrame({"mask_index": index[0], "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"], "method": method, "count_point_id": ids[hidden], "estimate": estimates[hidden], "observed": y[hidden], "reachable": reachable[hidden]}))
        print(f"{method}: MAE {np.mean(np.abs(estimates[hidden] - y[hidden])):.3f}, {int((~reachable[hidden]).sum())} hidden points no known point can reach")

    OUT_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUT_PREDICTIONS, index=False)
    print(f"\n{hidden.sum()} hidden of {len(df)} count points, values are log(all_motor_vehicles)")
    print(f"Saved {OUT_MASK} and {OUT_PREDICTIONS}")


if __name__ == "__main__":
    main()
