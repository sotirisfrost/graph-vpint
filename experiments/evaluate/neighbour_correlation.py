import numpy as np
import pandas as pd

from experiments.evaluate.run_shared_masks import SD_ROAD_K, STRAIGHT_K
from experiments.prepare.london_data import RESULTS, load_london
from graph_vpint.graphs import knn_graph, same_road_graph

STRAIGHT_KS = sorted({1, 4, 8, STRAIGHT_K})
ROAD_KS = sorted({1, 2, SD_ROAD_K})
OUT = RESULTS / "neighbour_correlation.csv"


def neighbour_mean(adj, values):
    """Mean of each node's neighbours' values (NaN for nodes without neighbours)."""
    degree = np.asarray(adj.sum(axis=1)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(degree > 0, (adj @ values) / degree, np.nan)


def correlation(a, b):
    """Pearson correlation over the entries where both are finite, and how many there are."""
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def morans_i(adj, values, n_permutations=999, seed=0):
    """Moran's I with row-standardised weights, and a one-sided permutation p-value."""
    degree = np.asarray(adj.sum(axis=1)).ravel()
    keep = degree > 0
    z = values - values[keep].mean()

    def statistic(v):
        lag = neighbour_mean(adj, v)
        return float(np.sum(v[keep] * lag[keep]) / np.sum(v[keep] ** 2))

    observed = statistic(z)
    permuted = [statistic(np.random.default_rng(seed + i).permutation(z)) for i in range(n_permutations)]
    return observed, (1 + np.sum(np.array(permuted) >= observed)) / (n_permutations + 1)


def report(measured_only):
    """How similar a point's traffic is to its neighbours', for straight-line and same-road neighbours."""
    df = load_london(log_scale=True, measured_only=measured_only)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    roads = df["road_name"].astype(str).to_numpy()

    # leave-one-out road-category mean (so a point's own value is not in its category mean)
    category = df["road_category"].astype(str)
    sums, counts = category.map(df.groupby(category)["traffic"].sum()), category.map(category.value_counts())
    category_mean = ((sums - df["traffic"]) / (counts - 1)).to_numpy(dtype=float)
    residual = y - category_mean

    graphs = {f"nearest {k} (straight line)": knn_graph(coords, k, "symmetric") for k in STRAIGHT_KS}
    graphs.update({f"nearest {k} on same road": same_road_graph(coords, roads, k) for k in ROAD_KS})
    rows = []
    for name, adj in graphs.items():
        r, n = correlation(y, neighbour_mean(adj, y))
        r_residual, _ = correlation(residual, neighbour_mean(adj, residual))
        rows.append({"neighbours": name, "points_with_neighbours": n, "corr_traffic": round(r, 3), "corr_after_category": round(r_residual, 3)})

    print(f"\n{len(df)} London count points ({'measured on their own link' if measured_only else 'all counted'}), log traffic")
    print(pd.DataFrame(rows).to_string(index=False))
    r_category, _ = correlation(y, category_mean)
    print(f"Road category alone: correlation {r_category:.3f} (explains {r_category ** 2:.0%} of the variance)")
    mi, p = morans_i(knn_graph(coords, 8, "symmetric"), y)
    mi_residual, p_residual = morans_i(knn_graph(coords, 8, "symmetric"), residual)
    print(f"Moran's I (8 nearest, straight line): traffic {mi:.3f} (p = {p:.3f}), after category {mi_residual:.3f} (p = {p_residual:.3f})")
    rows.append({"neighbours": "road category mean (leave one out)", "points_with_neighbours": len(df), "corr_traffic": round(r_category, 3), "corr_after_category": np.nan})
    rows.append({"neighbours": "Moran's I, 8 nearest (straight line)", "points_with_neighbours": len(df), "corr_traffic": round(mi, 3), "corr_after_category": round(mi_residual, 3)})
    return pd.DataFrame(rows).assign(point_set=len(df))


def main():
    """Neighbour correlation on the main set (637 points) and, for comparison, on all 709 counted points."""
    pd.set_option("display.width", 160)
    pd.concat([report(measured_only=True), report(measured_only=False)], ignore_index=True).to_csv(OUT, index=False)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
