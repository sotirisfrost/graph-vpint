"""Reusable OSM feature extraction from 03_osm_features.ipynb.

Feature definitions and POI deduplication are shared between sensor and grid locations.
"""
from pathlib import Path
import geopandas as gpd
import pandas as pd

TARGET_CRS = "EPSG:27700"

poi_groups = {
    "grocery": [
        "supermarket",
        "convenience",
        "greengrocer",
        "butcher",
        "bakery"
    ],

    "retail": [
        "clothes",
        "mall",
        "department_store",
        "furniture_shop",
        "doityourself",
        "shoe_shop",
        "beauty_shop",
        "jeweller",
        "mobile_phone_shop",
        "computer_shop",
        "bookshop",
        "sports_shop",
        "gift_shop",
        "toy_shop",
        "garden_centre",
        "market_place"
    ],

    "food_hospitality": [
        "restaurant",
        "cafe",
        "fast_food",
        "pub",
        "bar",
        "food_court",
        "hotel",
        "hostel",
        "guesthouse"
    ],

    "education": [
        "school",
        "kindergarten",
        "college",
        "university"
    ],

    "healthcare": [
        "hospital",
        "clinic",
        "doctors",
        "dentist",
        "pharmacy"
    ]
}

road_groups = {
    "major_roads": [
        "motorway", "motorway_link",
        "trunk", "trunk_link",
        "primary", "primary_link"
    ],

    "intermediate_roads": [
        "secondary", "secondary_link",
        "tertiary", "tertiary_link"
    ],

    "local_roads": [
        "residential", "unclassified", "living_street"
    ],

    "service_roads": [
        "service"
    ],

    "active_mobility": [
        "footway", "cycleway", "pedestrian",
        "path", "steps", "bridleway"
    ]
}

landuse_groups = {
    "residential": ["residential"],
    "commercial": ["commercial"],
    "retail": ["retail"],
    "industrial": ["industrial"],
    "green_recreational": [
        "grass", "forest", "park", "scrub",
        "meadow", "recreation_ground", "heath",
        "nature_reserve", "allotments"
    ]
}

transport_groups = {
    "bus_infrastructure": [
        "bus_stop", "bus_station"
    ],
    "rail_infrastructure": [
        "railway_station", "tram_stop"
    ]
}

traffic_groups = {
    "traffic_signals": ["traffic_signals"],
    "roundabouts": ["mini_roundabout"],
    "motorway_junctions": ["motorway_junction"],
    "parking": ["parking"],
    "fuel_stations": ["fuel"]
}

# Map each selected layer to its shapefile
selected_layers = {
    "buildings": "gis_osm_buildings_a_free_1.shp",
    "roads": "gis_osm_roads_free_1.shp",
    "pois_points": "gis_osm_pois_free_1.shp",
    "pois_polygons": "gis_osm_pois_a_free_1.shp",
    "landuse": "gis_osm_landuse_a_free_1.shp",
    "transport": "gis_osm_transport_free_1.shp",
    "traffic": "gis_osm_traffic_free_1.shp"
}

def load_osm_data(osm_dir, *, bbox=None, boundary=None):
    """Load OSM layers and deduplicated POIs.

    bbox is in the source shapefiles' CRS (WGS84 for Geofabrik).
    An optional boundary must be a Shapely geometry in EPSG:27700.
    All numbered parts of split shapefiles are included.
    The default preserves compatibility with the London pilot notebooks.
    """
    osm_dir = Path(osm_dir)
    layers_projected = {}
    for name, filename in selected_layers.items():
        pattern = filename.removesuffix("1.shp") + "*.shp"
        paths = sorted(osm_dir.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"Missing OSM layer: {pattern} in {osm_dir}")
        parts = [gpd.read_file(path, bbox=bbox).to_crs(TARGET_CRS)
                 for path in paths]
        layers_projected[name] = gpd.GeoDataFrame(
            pd.concat(parts, ignore_index=True),
            geometry="geometry", crs=TARGET_CRS
        )
    pois_points = layers_projected["pois_points"]
    pois_polygons = layers_projected["pois_polygons"]

    # Collect all selected POI categories
    selected_poi_classes = {
        category
        for categories in poi_groups.values()
        for category in categories
    }

    # Filter both POI layers
    selected_points = pois_points[
        pois_points["fclass"].isin(selected_poi_classes)
    ].copy()

    selected_polygons = pois_polygons[
        pois_polygons["fclass"].isin(selected_poi_classes)
    ].copy()

    for gdf in [selected_points, selected_polygons]:

        gdf["name_normalized"] = (
            gdf["name"]
            .fillna("")
            .str.casefold()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Find intersecting point-polygon pairs
    poi_matches = gpd.sjoin(
        selected_points[
            ["osm_id", "fclass", "name_normalized", "geometry"]
        ],
        selected_polygons[
            ["osm_id", "fclass", "name_normalized", "geometry"]
        ],
        how="inner",
        predicate="intersects"
    )

    # Match categories and non-empty names
    probable_duplicates = poi_matches[
        (poi_matches["fclass_left"] ==
         poi_matches["fclass_right"])
        &
        (poi_matches["name_normalized_left"] ==
         poi_matches["name_normalized_right"])
        &
        (poi_matches["name_normalized_left"] != "")
    ]

    print(
        "Probable duplicate point records:",
        probable_duplicates.index.nunique()
    )

    # Remove probable cross-layer duplicates
    clean_points = selected_points.drop(
        index=probable_duplicates.index.unique()
    ).copy()

    clean_polygons = selected_polygons.copy()

    # Remove identical records within each layer
    duplicate_columns = [
        "osm_id",
        "fclass",
        "name_normalized",
        "geometry"
    ]

    clean_points = clean_points.drop_duplicates(
        subset=duplicate_columns
    )

    clean_polygons = clean_polygons.drop_duplicates(
        subset=duplicate_columns
    )

    # Record the original geometry type
    clean_points["source_geometry"] = "point"
    clean_polygons["source_geometry"] = "polygon"

    # Combine both layers
    pois_combined = gpd.GeoDataFrame(
        pd.concat(
            [clean_points, clean_polygons],
            ignore_index=True
        ),
        geometry="geometry",
        crs=TARGET_CRS
    )

    if boundary is None:
        boundary = (gpd.read_file(osm_dir / "greater-london.geojson")
                    .to_crs(TARGET_CRS).geometry.union_all())
    return layers_projected, pois_combined, boundary


def extract_building_count(neighbourhoods, buildings):

    # Find buildings intersecting each neighbourhood
    matches = gpd.sjoin(
        neighbourhoods[["geometry"]],
        buildings[["geometry"]],
        how="inner",
        predicate="intersects"
    )

    # Count buildings per neighbourhood
    counts = matches.groupby(level=0).size()

    # Assign zero to neighbourhoods without buildings
    return counts.reindex(
        neighbourhoods.index,
        fill_value=0
    )


def extract_building_coverage(neighbourhoods, buildings):

    coverage = []
    # Spatial index for finding nearby objects efficiently --> sindex
    spatial_index = buildings.sindex

    for neighbourhood in neighbourhoods.geometry:

        # Find intersecting buildings efficiently
        indices = spatial_index.query(
            neighbourhood,
            predicate="intersects"
        )

        if len(indices) == 0:
            coverage.append(0.0)
            continue

        selected = buildings.geometry.iloc[indices]

        # Keep only building areas inside the buffer
        clipped = selected.intersection(neighbourhood)

        # Merge overlapping areas
        occupied_area = clipped.union_all().area

        coverage.append(
            occupied_area / neighbourhood.area
        )

    return pd.Series(
        coverage,
        index=neighbourhoods.index,
        name="building_coverage"
    )


def extract_road_lengths(neighbourhoods, roads, road_groups):

    features = pd.DataFrame(index=neighbourhoods.index)

    for group_name, categories in road_groups.items():

        # Select roads belonging to the current group
        selected_roads = roads[
            roads["fclass"].isin(categories)
        ]

        spatial_index = selected_roads.sindex
        lengths = []

        for neighbourhood in neighbourhoods.geometry:

            # Find intersecting roads
            indices = spatial_index.query(
                neighbourhood,
                predicate="intersects"
            )

            selected = selected_roads.geometry.iloc[indices]

            # Keep road portions inside the neighbourhood
            clipped = selected.intersection(neighbourhood)

            # Sum lengths and convert to kilometres
            total_length = clipped.length.sum() / 1000

            lengths.append(total_length)

        features[f"{group_name}_length_km"] = lengths

    return features


def extract_landuse_coverage(
    neighbourhoods,
    landuse,
    landuse_groups
):
    features = pd.DataFrame(index=neighbourhoods.index)

    for group_name, categories in landuse_groups.items():

        selected = landuse[
            landuse["fclass"].isin(categories)
        ]

        features[f"{group_name}_coverage"] = (
            extract_building_coverage(
                neighbourhoods,
                selected
            )
        )

    return features


def extract_grouped_counts(neighbourhoods, objects, groups):
    features = pd.DataFrame(index=neighbourhoods.index)

    for group_name, categories in groups.items():

        # Select objects belonging to the current group
        selected = objects[
            objects["fclass"].isin(categories)
        ]

        # Find objects intersecting each neighbourhood
        matches = gpd.sjoin(
            neighbourhoods[["geometry"]],
            selected[["geometry"]],
            how="inner",
            predicate="intersects"
        )

        # Count objects per neighbourhood
        counts = matches.groupby(level=0).size()

        features[f"{group_name}_count"] = (
            counts.reindex(
                neighbourhoods.index,
                fill_value=0
            )
        )

    return features


def extract_spatial_features(
    neighbourhoods,
    layers,
    pois,
    road_groups,
    landuse_groups,
    transport_groups,
    traffic_groups,
    poi_groups
):

    building_features = pd.DataFrame({
        "building_count": extract_building_count(
            neighbourhoods,
            layers["buildings"]
        ),
        "building_coverage": extract_building_coverage(
            neighbourhoods,
            layers["buildings"]
        )
    })

    road_features = extract_road_lengths(
        neighbourhoods,
        layers["roads"],
        road_groups
    )

    landuse_features = extract_landuse_coverage(
        neighbourhoods,
        layers["landuse"],
        landuse_groups
    )

    transport_features = extract_grouped_counts(
        neighbourhoods,
        layers["transport"],
        transport_groups
    )

    traffic_features = extract_grouped_counts(
        neighbourhoods,
        layers["traffic"],
        traffic_groups
    )

    poi_features = extract_grouped_counts(
        neighbourhoods,
        pois,
        poi_groups
    )

    # Combine all feature groups column-wise
    return pd.concat(
        [
            building_features,
            road_features,
            landuse_features,
            transport_features,
            traffic_features,
            poi_features
        ],
        axis=1
    )


def features_at_points(points, radius, layers, pois, boundary):
    """Extract the same 24 features at any point locations in EPSG:27700.

    Returns the feature table and a separate OSM coverage diagnostic.
    """
    if points.crs is None or points.crs.to_epsg() != 27700:
        raise ValueError("Points must use EPSG:27700")
    if not points.index.is_unique:
        raise ValueError("Point indices must be unique")
    if radius <= 0:
        raise ValueError("Radius must be positive")
    neighbourhoods = points.copy()
    neighbourhoods.geometry = points.geometry.buffer(radius)
    features = extract_spatial_features(
        neighbourhoods, layers, pois, road_groups, landuse_groups,
        transport_groups, traffic_groups, poi_groups
    )
    coverage = (
        neighbourhoods.geometry.intersection(boundary).area
        / neighbourhoods.geometry.area
    ).clip(0, 1).rename("osm_coverage")
    return features, coverage
