import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CONVERGED = ("tolerance", "baseline")


def summarise(results, by=("missing", "variant", "mode"), metrics=("mae", "rmse")):
    """Robust summary of a results table: errors averaged over the converged runs only."""
    results = results.copy()
    results["_ok"] = results["outcome"].isin(CONVERGED)
    for metric in metrics:
        results[metric] = results[metric].where(results["_ok"])

    aggregations = {"runs": ("_ok", "size"), "converged": ("_ok", "mean")}
    for metric in metrics:
        aggregations[metric] = (metric, "mean")
    aggregations[f"{metrics[0]}_sd"] = (metrics[0], "std")
    return results.groupby(list(by), sort=False).agg(**aggregations)


def _select(results, method):
    """Rows of one method, chosen with a dict like {"variant": "SD", "mode": "same_road"}."""
    keep = np.ones(len(results), dtype=bool)
    for column, value in method.items():
        keep &= (results[column] == value).to_numpy()
    return results[keep]


def holm(p_values):
    """Holm correction for testing several comparisons at once (returns adjusted p-values)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def paired_test(results, a, b, by="missing", metric="mae", pair_on="mask_index"):
    """Paired Wilcoxon signed-rank test of method a against method b over the masks."""
    rows = []
    for value, group in results.groupby(by, sort=False):
        group = group[group["outcome"].isin(CONVERGED)]
        runs_a, runs_b = _select(group, a), _select(group, b)
        if runs_a[pair_on].duplicated().any() or runs_b[pair_on].duplicated().any():
            raise ValueError(f"a and b must each select one run per mask, got several for {by} = {value}")

        pairs = runs_a[[pair_on, metric]].merge(runs_b[[pair_on, metric]], on=pair_on, suffixes=("_a", "_b"))
        if pairs.empty:
            raise ValueError(f"no paired runs for {by} = {value}, check the selections {a} and {b}")
        error_a, error_b = pairs[f"{metric}_a"].to_numpy(), pairs[f"{metric}_b"].to_numpy()

        p_value = 1.0 if np.all(error_a == error_b) else float(wilcoxon(error_a, error_b).pvalue)
        rows.append({by: value, "pairs": len(pairs), f"{metric}_a": error_a.mean(), f"{metric}_b": error_b.mean(), "difference": (error_a - error_b).mean(), "a_better": int((error_a < error_b).sum()), "p_value": p_value})
    return pd.DataFrame(rows)
