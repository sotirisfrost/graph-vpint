"""Grid construction and aggregation for sensor-level VPint evaluation."""

import numpy as np
import geopandas as gpd


def construct_grid(coords, resolution, offset=(0, 0)):

    shift = np.asarray(offset) * resolution

    origin = (
        np.floor((coords.min(axis=0) - shift) / resolution)
        * resolution
        + shift
    )

    indices = np.floor(
        (coords - origin) / resolution
    ).astype(int)

    cols = indices[:, 0]
    rows = indices[:, 1]

    width = cols.max() + 1
    height = rows.max() + 1

    cell_ids = rows * width + cols

    return {
        "resolution": resolution,
        "origin": origin,
        "offset": offset,
        "rows": rows,
        "cols": cols,
        "shape": (height, width),
        "cell_ids": cell_ids
    }


def aggregate_grid(grid, y, known):

    n_cells = np.prod(grid["shape"])
    cell_ids = grid["cell_ids"]

    counts = np.bincount(
        cell_ids[known],
        minlength=n_cells
    )

    sums = np.bincount(
        cell_ids[known],
        weights=y[known],
        minlength=n_cells
    )

    cell_known = counts > 0
    cell_values = np.full(n_cells, np.nan)

    cell_values[cell_known] = (
        sums[cell_known] / counts[cell_known]
    )

    return cell_values, cell_known


def get_grid_centres(grid):

    height, width = grid["shape"]
    resolution = grid["resolution"]
    origin = grid["origin"]

    rows, cols = np.indices((height, width))

    x = origin[0] + (cols.ravel() + 0.5) * resolution
    y = origin[1] + (rows.ravel() + 0.5) * resolution

    centres = gpd.GeoDataFrame(
        {
            "cell_id": np.arange(height * width),
            "easting": x,
            "northing": y
        },
        geometry=gpd.points_from_xy(x, y),
        crs="EPSG:27700"
    )

    return centres.set_index("cell_id")


def map_to_sensors(grid, estimates):
    """Map row-major grid estimates to original sensor order."""
    return np.asarray(estimates)[grid["cell_ids"]]
