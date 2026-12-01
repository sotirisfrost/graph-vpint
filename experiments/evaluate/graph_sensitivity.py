import sys
import time
import numpy as np
import pandas as pd

from graph_vpint.masks import load_masks
from graph_vpint.priors import group_mean_prior
from graph_vpint.diagnostics import graph_report
from graph_vpint.analysis import holm, paired_test
from graph_vpint.graphs import knn_graph, same_road_graph
from experiments.prepare.london_data import RESULTS, UNNAMED_ROADS, load_london
from experiments.evaluate.run_shared_masks import MASKS, RA_ROAD_K, SD_ROAD_K, road_aware, sd

KS = (4, 8, 16) # k values for k-NN graphs
MODES = ("symmetric", "mutual") # modes for k-NN graphs
OUT_RUNS = RESULTS / "graph_sensitivity.csv"
OUT_TESTS = RESULTS / "graph_sensitivity_tests.csv"


def build(coords, road_names):
    """The six straight-line graphs (symmetric and mutual, k = 4, 8, 16) and the road graph each rule uses."""
    graphs = {f"{mode} k={k}": knn_graph(coords, k, mode) for mode in MODES for k in KS}
    return graphs, {"SD": same_road_graph(coords, road_names, SD_ROAD_K), "road-aware": same_road_graph(coords, road_names, RA_ROAD_K)}


def run():
    """SD and road-aware on every graph and test mask (tuned per mask as in run_shared_masks), with what each graph leaves unreachable."""
    df = load_london(log_scale=True)
    coords = df[["easting", "northing"]].to_numpy(dtype=float)
    y = df["traffic"].to_numpy(dtype=float)
    road_names = df["road_name"].astype(str).to_numpy()
    prior_function = group_mean_prior(road_names, df["road_category"].astype(str).to_numpy())
    unnamed = np.isin(road_names, UNNAMED_ROADS)
    rules = {"SD": lambda adj, y_known, known, seed: sd(adj, y_known, known, seed), "road-aware": lambda adj, y_known, known, seed: road_aware(adj, y_known, known, seed, prior_function, unnamed)}
    knn, road = build(coords, road_names)
    masks, _ = load_masks(MASKS)

    rows, start = [], time.perf_counter()
    for i, mask in enumerate(masks):
        known, hidden = mask["known"], ~mask["known"]
        y_known = np.where(known, y, np.nan)
        for rule, method in rules.items():
            for graph, adj in {**knn, "road graph": road[rule]}.items():
                report = graph_report(adj, known)
                estimates, outcome, iterations = method(adj, y_known, known, mask["seed"])
                error = estimates[hidden] - y[hidden]
                rows.append({"mask_index": i, "mask_type": mask["mask_type"], "missing": mask["missing"], "seed": mask["seed"], "rule": rule, "graph": graph, "mean_degree": report.degree_mean, "isolated": report.n_isolated, "components": report.n_components, "components_without_known": report.n_components_without_known, "unreachable_hidden": report.n_unreachable_missing, "n_test": int(hidden.sum()), "outcome": outcome, "iterations": iterations, "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))})
        print(f"\r{i + 1}/{len(masks)} masks, {time.perf_counter() - start:.0f} s", end="", flush=True)
    print()
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT_RUNS, index=False)
    return runs


def tests(runs):
    """Paired Wilcoxon over the 10 masks: every straight-line graph against the road graph, per rule (Holm within rule, mask type and missing share)."""
    tables = []
    for (mask_type, rule), group in runs.groupby(["mask_type", "rule"], sort=False):
        for graph in group["graph"].unique():
            if graph != "road graph":
                tables.append(paired_test(group, {"graph": graph}, {"graph": "road graph"}).assign(mask_type=mask_type, rule=rule, graph=graph))
    table = pd.concat(tables, ignore_index=True)
    table["p_holm"] = table.groupby(["mask_type", "rule", "missing"])["p_value"].transform(holm)
    table = table[["mask_type", "rule", "missing", "graph", "pairs", "mae_a", "mae_b", "difference", "p_value", "p_holm"]]
    table.to_csv(OUT_TESTS, index=False)
    return table


def summary(runs):
    """MAE per graph and rule, and how many hidden points each graph leaves without a known point."""
    pd.set_option("display.width", 250)
    order = [f"{m} k={k}" for m in MODES for k in KS] + ["road graph"]
    mae = runs.pivot_table(index=["rule", "graph"], columns=["mask_type", "missing"], values="mae").round(3)
    print("MAE (log traffic), mean over 10 masks:")
    print(mae.reindex(order, level="graph").to_string())
    structure = runs[runs["rule"] == "SD"].groupby(["graph", "missing"])[["mean_degree", "components", "components_without_known", "unreachable_hidden"]].mean().round(1).unstack("missing")
    print("\nGraph structure (mean over both mask types. unreachable = hidden points with no known point in their group):")
    print(structure.reindex(order).to_string())
    print(f"\nRuns that did not converge: {(runs['outcome'] != 'tolerance').sum()} of {len(runs)}")


def main():
    """Run (or with `summary` only reread), print the tables and the paired tests."""
    runs = pd.read_csv(OUT_RUNS) if sys.argv[1:] == ["summary"] else run()
    summary(runs)
    table = tests(runs)
    print("\nStraight-line graph against the road graph (negative difference = straight-line graph better):")
    print(table.round(4).to_string(index=False))
    print(f"\nSaved {OUT_RUNS} and {OUT_TESTS}")


if __name__ == "__main__":
    main()
