import numpy as np
import pandas as pd

from experiments.prepare.london_data import ROOT, load_london
from graph_vpint.graphs import knn_graph
from graph_vpint.masks import check_masks, hidden_neighbour_share, load_masks, make_masks, save_masks

FRACTIONS = (0.2, 0.5, 0.8)
SEEDS = range(10) # 10 masks per type and fraction
WALK_LENGTH = 10 # random walks of length 10 are used to make the clustered masks
WALK_K = 8 # random walks move on the 8-nearest-neighbour graph
OUT = ROOT / "masks" / "london_2024.npz"


def main():
    """Make the shared random and clustered masks for both of us and save them to masks/london_2024.npz."""
    df = load_london(log_scale=True)
    ids = df["count_point_id"].to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError("count_point_id is not unique")
    walk_graph = knn_graph(df[["easting", "northing"]].to_numpy(dtype=float), WALK_K, "symmetric")

    masks = make_masks(walk_graph, FRACTIONS, SEEDS, WALK_LENGTH)
    check_masks(masks, len(df))
    OUT.parent.mkdir(exist_ok=True)
    save_masks(OUT, masks, ids)

    loaded, loaded_ids = load_masks(OUT)
    if not np.array_equal(loaded_ids, ids) or any(not np.array_equal(a["known"], b["known"]) for a, b in zip(masks, loaded)):
        raise ValueError("masks changed when saved and loaded again")

    rows = [{"mask_type": m["mask_type"], "missing": m["missing"], "hidden": int((~m["known"]).sum()), "hidden_neighbours": hidden_neighbour_share(walk_graph, m["known"])} for m in masks]
    summary = pd.DataFrame(rows).groupby(["mask_type", "missing"]).agg(masks=("hidden", "size"), hidden_points=("hidden", "mean"), hidden_neighbours=("hidden_neighbours", "mean"))
    print(f"{len(masks)} masks over {len(df)} count points")
    print("hidden_neighbours = share of a hidden point's 8 nearest neighbours that are also hidden (about the missing fraction for random gaps)")
    print(summary.round(3))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
