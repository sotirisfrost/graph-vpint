import numpy as np


def same_road_mean(road_names, y, known, fallback):
    """Predict every point with the average of the known points on its road."""
    road_names = np.asarray(road_names).astype(str)
    y = np.asarray(y, dtype=float).ravel()
    known = np.asarray(known, dtype=bool).ravel()
    if road_names.shape[0] != y.shape[0] or known.shape[0] != y.shape[0]:
        raise ValueError(f"road_names, y and known must have the same length, got {road_names.shape[0]}, {y.shape[0]} and {known.shape[0]}")

    estimates = np.broadcast_to(np.asarray(fallback, dtype=float), y.shape).copy()
    for road in np.unique(road_names[known]):
        members = road_names == road
        estimates[members] = np.mean(y[members & known])
    return np.where(known, y, estimates)
