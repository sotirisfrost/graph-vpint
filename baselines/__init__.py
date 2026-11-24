import numpy as np

from .simple import same_road_mean
from .spatial import idw, ordinary_kriging, tune_idw_power


def _first_feature(features):
    """One feature per point (the first column if there are several)."""
    if features is None:
        raise ValueError("this baseline needs features")
    features = np.asarray(features, dtype=float)
    return features if features.ndim == 1 else features[:, 0]


BASELINES = {
    "same-road mean": lambda coords, y, known, features, road_names, seed: same_road_mean(road_names, y, known, fallback=_first_feature(features)),
    "IDW": lambda coords, y, known, features, road_names, seed: idw(coords, y, known, power=tune_idw_power(coords, y, known, seed=seed)),
    "kriging": lambda coords, y, known, features, road_names, seed: ordinary_kriging(coords, y, known),
    "kriging+feature": lambda coords, y, known, features, road_names, seed: ordinary_kriging(coords, y, known, trend=_first_feature(features))
}