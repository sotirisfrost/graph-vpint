import pandas as pd

from experiments.evaluate.run_shared_masks import METRICS, POINT_SETS

COLUMNS = [(t, m) for t in ("random", "clustered") for m in (0.2, 0.5, 0.8)]
ERRORS = {"mae": ("log_mae", 3), "rmse": ("log_rmse", 3), "mae_raw": ("mae_vehicles_per_day", 0), "rmse_raw": ("rmse_vehicles_per_day", 0)}
OURS = ("road-aware OSM prior", "road-aware road graph")


def save(table, folder, name, digits=3):
    """Write one table as CSV and as a LaTeX tabular."""
    folder.mkdir(parents=True, exist_ok=True)
    percent = lambda c: f"{c:.0%}" if isinstance(c, float) and 0 < c < 1 else c
    table = table.rename(columns=percent)
    table.to_csv(folder / f"{name}.csv")
    table.to_latex(folder / f"{name}.tex", float_format=f"%.{digits}f", na_rep="", escape=True)
    return name


def mean_sd(values, index, digits=3):
    """'mean ± sd' over the masks, one column per mask type and missing share, plus the mean over all masks."""
    grouped = values.groupby([index, "mask_type", "missing"])["value"].agg(["mean", "std"])
    text = grouped.apply(lambda r: f"{r['mean']:.{digits}f} ± {r['std']:.{digits}f}", axis=1).unstack(["mask_type", "missing"]).reindex(columns=COLUMNS)
    overall = values.groupby(index)["value"].mean()
    text[("all", "")] = overall.map(lambda v: f"{v:.{digits}f}")
    return text.loc[overall.sort_values().index]


def main_results(results):
    """One 'mean ± sd' table per error measure (MAE and RMSE, on log traffic and in vehicles per day) for every method, from shared_runs.csv."""
    runs = pd.read_csv(results / "shared_runs.csv")
    return {name: mean_sd(runs.rename(columns={column: "value"}), "method", digits) for column, (name, digits) in ERRORS.items()}


def paired_tests(results, ours="road-aware OSM prior", metric="mae"):
    """One method against every other: difference in MAE (negative = ours better) and Holm p-value, on log traffic (mae) or vehicles per day (mae_raw)."""
    tests = pd.read_csv(results / "shared_tests.csv")
    tests = tests[(tests["ours"] == ours) & (tests["metric"] == metric)]
    tests = tests.assign(cell=tests.apply(lambda r: f"{r['difference']:+.{0 if metric == 'mae_raw' else 3}f} (p = {r['p_holm']:.3f})", axis=1))
    return tests.pivot_table(index="baseline", columns=["mask_type", "missing"], values="cell", aggfunc="first").reindex(columns=COLUMNS)


def tuning(results):
    """Mean MAE over the 60 tuning masks for every setting, and the chosen (lowest) setting per method."""
    tables = pd.concat([pd.read_csv(f) for f in sorted((results / "tuning").glob("*.csv"))], ignore_index=True)
    grid = tables.groupby(["method", "setting"])["mae"].agg(["mean", "std"]).round(3)
    chosen = grid.loc[grid.groupby(level="method")["mean"].idxmin()].reset_index().set_index("method").sort_values("mean")
    return grid, chosen


def neighbour_correlation(results):
    """Correlation of a point's log traffic with its neighbours' mean, on 637 and 709 points."""
    table = pd.read_csv(results / "neighbour_correlation.csv")
    return table.pivot_table(index="neighbours", columns="point_set", values=["corr_traffic", "corr_after_category"], sort=False).round(3)


def convergence(results):
    """Spectral radius, convergence and iterations per setting and rule from the convergence check."""
    runs = pd.read_csv(results / "convergence_check.csv")
    runs = runs.assign(correct=runs["predicted"] == runs["converged"], value=runs["value"].where(runs["setting"] != "London tuned", "tuned"))
    return runs.groupby(["setting", "rule", "value"]).agg(runs=("correct", "size"), radius_mean=("radius", "mean"), radius_max=("radius", "max"), converged=("converged", "mean"), iterations_median=("iterations", "median"), prediction_correct=("correct", "mean")).round(3)


def graph_sensitivity(results):
    """RQ3: log MAE per rule and graph, and the hidden points each graph leaves unreachable."""
    runs = pd.read_csv(results / "graph_sensitivity.csv")
    mae = runs.pivot_table(index=["rule", "graph"], columns=["mask_type", "missing"], values="mae").reindex(columns=COLUMNS).round(3)
    structure = runs[runs["rule"] == "SD"].pivot_table(index="graph", columns="missing", values=["components", "unreachable_hidden"]).round(1)
    return mae, structure


def walk_length(results):
    """Log MAE of the main methods for clustered masks with walks of 5, 10 and 25 steps."""
    runs = pd.read_csv(results / "walk_length_check.csv")
    return runs.pivot_table(index="method", columns=["walk_length", "missing"], values="mae").round(3)


def main():
    """Write every table of both point sets to results/results_*/tables (CSV and LaTeX)."""
    for point_set in ("637", "709"):
        results = POINT_SETS[point_set][2]
        out = results / "tables"
        saved = [save(table, out, f"main_results_{name}") for name, table in main_results(results).items()]
        present = set(pd.read_csv(results / "shared_tests.csv")["ours"])
        saved += [save(paired_tests(results, ours, metric), out, f"tests_{ours.replace(' ', '_').replace('-', '_')}_{metric}") for ours in OURS if ours in present for metric in METRICS]
        saved.append(save(walk_length(results), out, "walk_length"))
        if point_set == "637":
            grid, chosen = tuning(results)
            sensitivity, structure = graph_sensitivity(results)
            saved += [save(grid, out, "tuning_all_settings"), save(chosen, out, "tuning_chosen"), save(neighbour_correlation(results), out, "neighbour_correlation"), save(convergence(results), out, "convergence"), save(sensitivity, out, "graph_sensitivity_mae"), save(structure, out, "graph_structure", digits=1)]
        print(f"{point_set} points: saved {', '.join(saved)} to {out}")


if __name__ == "__main__":
    main()
