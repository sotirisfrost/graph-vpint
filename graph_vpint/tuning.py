import numpy as np
from dataclasses import dataclass
from .propagation import propagate, propagate_anchored, propagate_with_prior

DEFAULT_GAMMAS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1)
DEFAULT_SHRINKS = (0.3, 1.0, 3.0, 10.0, 30.0)


@dataclass
class TuningResult:
    """best: the chosen value. errors: mean validation error for every candidate (inf if any of its runs did not converge)."""
    best: float
    errors: dict

    def table(self):
        """Candidates and their errors as (value, error) pairs, sorted by value."""
        return sorted(self.errors.items())


def validation_masks(known, fraction=0.2, n_repeats=3, seed=None):
    """Masks for tuning: each hides a random `fraction` of the known points."""
    known = np.asarray(known, dtype=bool).ravel()
    known_idx = np.flatnonzero(known)
    n_valid = int(round(fraction * known_idx.size))
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")
    if n_valid < 1 or n_valid >= known_idx.size:
        raise ValueError(f"cannot hide {fraction:.0%} of {known_idx.size} known points and still keep some known")

    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(n_repeats):
        hidden = rng.choice(known_idx, size=n_valid, replace=False)
        validation = np.zeros_like(known)
        validation[hidden] = True
        masks.append((known & ~validation, validation))
    return masks


def validation_error(adj, y, masks, gamma, **propagate_kwargs):
    """Mean absolute error on the validation points, averaged over the masks."""
    y = np.asarray(y, dtype=float).ravel()
    errors = []
    for train_known, validation in masks:
        result = propagate(adj, y, train_known, gamma=gamma, **propagate_kwargs)
        if not result.converged:
            return np.inf
        errors.append(np.mean(np.abs(result.estimates[validation] - y[validation])))
    return float(np.mean(errors))


def tune_gamma(adj, y, known, candidates=DEFAULT_GAMMAS, fraction=0.2, n_repeats=3, seed=None, **propagate_kwargs):
    """Choose SD-MRP's gamma using only the known points."""
    known = np.asarray(known, dtype=bool).ravel()
    # make sure the values of missing points cannot influence anything
    y = np.where(known, np.asarray(y, dtype=float).ravel(), np.nan)

    masks = validation_masks(known, fraction, n_repeats, seed)
    errors = {float(g): validation_error(adj, y, masks, g, **propagate_kwargs) for g in candidates}

    finite = {g: e for g, e in errors.items() if np.isfinite(e)}
    if not finite:
        raise ValueError("no candidate gamma converged on the validation sets")
    best = min(finite, key=finite.get)
    return TuningResult(best=best, errors=errors)


def tune_shrink(adj, y, known, prior_function, candidates=DEFAULT_SHRINKS, fraction=0.2, n_repeats=3, seed=None, shrink_for=None, anchored=False, **propagate_kwargs):
    """Choose `shrink` for `propagate_with_prior` (or `propagate_anchored` if anchored) using only the known points (shrink_for turns a candidate into the shrink, e.g. one value per node)."""
    run = propagate_anchored if anchored else propagate_with_prior
    known = np.asarray(known, dtype=bool).ravel()
    y = np.where(known, np.asarray(y, dtype=float).ravel(), np.nan)

    errors = {c: [] for c in candidates}
    for train_known, validation in validation_masks(known, fraction, n_repeats, seed):
        y_train = np.where(train_known, y, np.nan)
        prior = prior_function(train_known, y_train)
        for candidate in errors:
            shrink = candidate if shrink_for is None else shrink_for(candidate)
            result = run(adj, y_train, train_known, prior, shrink, **propagate_kwargs)
            errors[candidate].append(np.mean(np.abs(result.estimates[validation] - y[validation])) if result.converged else np.inf)

    errors = {shrink: float(np.mean(e)) for shrink, e in errors.items()}
    finite = {c: e for c, e in errors.items() if np.isfinite(e)}
    if not finite:
        raise ValueError("no candidate shrink converged on the validation sets")
    return TuningResult(best=min(finite, key=finite.get), errors=errors)
