import glob
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "results_637"
MEASURED = ("Manual count", "Automatic counter")
UNNAMED_ROADS = ("U", "C") # DfT labels shared by many unrelated minor roads (not road names)
OSM_FEATURES = ROOT / "data" / "processed" / "osm_features_england_240101" # England extract of 1 Jan 2024 (full coverage around every point)


def load_london(year=2024, log_scale=True, measured_only=True):
    """London points measured on their own link (all counted points, 709 in 2024, if measured_only is False)."""
    files = [f for f in sorted(glob.glob(str(ROOT / "data" / "*.csv"))) if "aadf" in Path(f).name.lower() and "direction" not in Path(f).name.lower()]
    if not files:
        raise FileNotFoundError("No AADF CSV found in data/ (see data/README.md)")

    df = pd.read_csv(files[0], low_memory=False)
    df = df[(df["region_name"] == "London") & (df["year"] == year) & (df["estimation_method"] == "Counted")]
    if measured_only:
        df = df[df["estimation_method_detailed"].isin(MEASURED)]
    df = df[["count_point_id", "easting", "northing", "road_name", "road_category", "road_type", "local_authority_name", "link_length_km", "all_motor_vehicles"]].reset_index(drop=True)
    if (df["all_motor_vehicles"] <= 0).any():
        raise ValueError("traffic must be positive to take the log")
    df["traffic"] = np.log(df["all_motor_vehicles"]) if log_scale else df["all_motor_vehicles"].astype(float)
    return df


def category_mean_feature(categories):
    """Return a function (known, y_known) -> mean of the known values in each point's road category (the feature-alone baseline)."""
    categories = np.asarray(categories).astype(str)

    def feature(known, y_known):
        f = np.full(len(categories), np.nanmean(y_known[known]))
        for category in np.unique(categories):
            members = categories == category
            if (members & known).any():
                f[members] = np.mean(y_known[members & known])
        return f

    return feature


def osm_features(df, radius=250):
    """Model inputs per count point: log(1 + the 24 OSM features within `radius` m, from notebook 03) and the road category as one-hot columns."""
    path = OSM_FEATURES / f"london_osm_features_{radius}m.csv"
    table = pd.read_csv(path).set_index("count_point_id").drop(columns="osm_coverage")
    missing = ~df["count_point_id"].isin(table.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} count points have no OSM features in {path.name}")
    osm = np.log1p(table.loc[df["count_point_id"]].to_numpy(dtype=float))
    return np.hstack([osm, pd.get_dummies(df["road_category"].astype(str)).to_numpy(dtype=float)])
