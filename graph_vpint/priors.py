import numpy as np
import pandas as pd


def make_folds(known, n_folds=None, seed=0):
    """Split the known points into folds: (N,) array with a fold number per known point and -1 for missing points."""
    known = np.asarray(known, dtype=bool).ravel()
    known_idx = np.flatnonzero(known)
    folds = np.full(known.shape[0], -1)
    if n_folds is None:
        folds[known_idx] = np.arange(known_idx.size)
    else:
        folds[np.random.default_rng(seed).permutation(known_idx)] = np.arange(known_idx.size) % n_folds
    return folds


def group_mean(groups, known, y_known, folds, fallback):
    """Mean of the known values in each point's group (e.g. its road)."""
    known = np.asarray(known, dtype=bool).ravel()
    table = pd.DataFrame({"group": np.asarray(groups), "fold": folds, "value": np.where(known, y_known, 0.0), "count": known.astype(float)})
    in_group = table.groupby("group")[["value", "count"]].transform("sum").to_numpy()
    in_fold = table.groupby(["group", "fold"])[["value", "count"]].transform("sum").to_numpy()
    total = np.where(known[:, None], in_group - in_fold, in_group)

    means = np.broadcast_to(np.asarray(fallback, dtype=float), known.shape).copy()
    filled = total[:, 1] > 0
    means[filled] = total[filled, 0] / total[filled, 1]
    return means, total[:, 1]


def group_mean_prior(*levels):
    """Prior from nested groups, most specific first, e.g. group_mean_prior(road_names, categories)."""
    levels = [np.asarray(level).astype(str) for level in levels]

    def prior(known, y_known):
        folds = make_folds(known)
        estimate = np.full(len(known), np.nanmean(y_known[known]))
        for groups in reversed(levels):
            estimate, _ = group_mean(groups, known, y_known, folds, fallback=estimate)
        return estimate

    return prior


def model_prior(build_features, model_factory, n_folds=5, seed=0):
    """Prior from a regression model that predicts the value of a point from its features."""

    def fit_predict(train, y_train, predict):
        features = np.asarray(build_features(train, y_train, make_folds(train, n_folds, seed)), dtype=float)
        return model_factory().fit(features[train], y_train[train]).predict(features[predict])

    def prior(known, y_known):
        known = np.asarray(known, dtype=bool).ravel()
        estimate = np.empty(known.shape[0])
        estimate[~known] = fit_predict(known, y_known, ~known)
        folds = make_folds(known, n_folds, seed)
        for fold in range(n_folds):
            held_out = folds == fold
            train = known & ~held_out
            estimate[held_out] = fit_predict(train, np.where(train, y_known, np.nan), held_out)
        return estimate

    return prior


def fitted_prior(features, model_factory):
    """Prior from a regression model trained on the known points and applied to every point."""
    features = np.asarray(features, dtype=float)

    def prior(known, y_known):
        known = np.asarray(known, dtype=bool).ravel()
        return model_factory().fit(features[known], np.asarray(y_known, dtype=float)[known]).predict(features)

    return prior


def cached(prior_function):
    """Remember the prior of every mask, so configurations that share a mask compute it only once."""
    memory = {}

    def prior(known, y_known):
        key = np.asarray(known, dtype=bool).tobytes()
        if key not in memory:
            memory[key] = prior_function(known, y_known)
        return memory[key].copy()

    return prior
