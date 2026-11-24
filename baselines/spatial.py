import numpy as np
from scipy.spatial import cKDTree
from pykrige.ok import OrdinaryKriging

from graph_vpint.tuning import validation_masks

DEFAULT_POWERS = (1.0, 2.0, 3.0)


def _check_inputs(coords, y, known):
    """Validate inputs and return them in a consistent form."""
    coords = np.asarray(coords, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    known = np.asarray(known, dtype=bool).ravel()
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {coords.shape}")
    if y.shape[0] != coords.shape[0] or known.shape[0] != coords.shape[0]:
        raise ValueError(f"y and known must have one entry per point ({coords.shape[0]}), got {y.shape[0]} and {known.shape[0]}")
    if not known.any():
        raise ValueError("at least one point must be known")
    if not np.all(np.isfinite(y[known])):
        raise ValueError("known values must be finite")
    return coords, y, known


def idw(coords, y, known, power=2.0, k=8):
    """Inverse distance weighting: weighted average of the k nearest known points (weight 1 / distance^power)."""
    coords, y, known = _check_inputs(coords, y, known)
    if power <= 0:
        raise ValueError(f"power must be positive, got {power}")
    known_idx = np.flatnonzero(known)
    k = min(k, known_idx.size)

    distance, idx = cKDTree(coords[known_idx]).query(coords, k=k)
    distance, idx = distance.reshape(len(coords), k), idx.reshape(len(coords), k)
    values = y[known_idx][idx]

    exact = distance == 0  # a known point at distance 0 gets all the weight (otherwise its weight would be infinite)
    with np.errstate(divide="ignore"):
        weights = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), 1.0 / distance ** power)
    estimates = np.sum(weights * values, axis=1) / np.sum(weights, axis=1)
    return np.where(known, y, estimates)


def tune_idw_power(coords, y, known, candidates=DEFAULT_POWERS, k=8, fraction=0.2, n_repeats=3, seed=None):
    """Choose IDW's power using only the known points (same validation scheme as `tune_gamma`)."""
    coords, y, known = _check_inputs(coords, y, known)
    y = np.where(known, y, np.nan)

    masks = validation_masks(known, fraction, n_repeats, seed)
    errors = {}
    for power in candidates:
        errors[power] = np.mean([np.mean(np.abs(idw(coords, y, train, power, k)[validation] - y[validation])) for train, validation in masks])
    return min(errors, key=errors.get)


def ordinary_kriging(coords, y, known, variogram_model="spherical", trend=None):
    """Ordinary kriging with a variogram fitted on the known points (pykrige)."""
    coords, y, known = _check_inputs(coords, y, known)
    trend = np.zeros_like(y) if trend is None else np.asarray(trend, dtype=float).ravel()
    if trend.shape[0] != y.shape[0] or not np.all(np.isfinite(trend)):
        raise ValueError(f"trend must be a finite array with one value per point ({y.shape[0]})")

    missing = ~known
    remainder = y[known] - trend[known]
    if np.ptp(remainder) < 1e-12:
        predicted = np.full(missing.sum(), remainder.mean()) # nothing left to interpolate (a variogram cannot be fitted to constant values)
    else:
        model = OrdinaryKriging(coords[known, 0], coords[known, 1], remainder, variogram_model=variogram_model)
        predicted, _ = model.execute("points", coords[missing, 0], coords[missing, 1])

    estimates = y.copy()
    estimates[missing] = np.asarray(predicted) + trend[missing]
    return estimates
