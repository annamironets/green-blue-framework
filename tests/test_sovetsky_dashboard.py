import base64
import json
import re

import geopandas as gpd
from shapely.geometry import Polygon

from green_blue.sovetsky_dashboard import create_interactive_map


def _write_collection(path, features):
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )


def test_create_interactive_map_embeds_layers_and_access_scenarios(tmp_path):
    data_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    data_dir.mkdir()
    output_dir.mkdir()
    boundary = gpd.GeoDataFrame(
        {"name": ["Test territory"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
        crs="EPSG:4326",
    )
    boundary.to_file(data_dir / "boundary.geojson", driver="GeoJSON")

    polygon = {
        "type": "Polygon",
        "coordinates": [[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.1]]],
    }
    point = {"type": "Point", "coordinates": [0.15, 0.15]}
    _write_collection(
        output_dir / "residential_access.geojson",
        [
            {
                "type": "Feature",
                "geometry": point,
                "properties": {
                    "building_id": "building-1",
                    "population": 12,
                    "snap_distance_m": 25,
                    "recreation_time_min": 4,
                    "forest_fund_reference_time_min": 9,
                    "ignored": "not embedded",
                },
            }
        ],
    )
    for filename, properties in (
        ("recreation_zones_clipped.geojson", {"functional_zone": "recreation"}),
        ("forest_fund_clipped.geojson", {"service_name": "forest"}),
        ("water_bodies.geojson", {"water": "lake"}),
        ("waterways.geojson", {"waterway": "stream"}),
    ):
        _write_collection(
            output_dir / filename,
            [{"type": "Feature", "geometry": polygon, "properties": properties}],
        )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "study_area": {
                    "building_population_estimate_in_boundary": 15,
                    "area_km2": 1,
                    "boundary_source": "private local path",
                },
                "walking_network": {
                    "nodes": 2,
                    "edges": 1,
                    "source_crs": "EPSG:32635",
                    "target_crs": "EPSG:32636",
                },
                "parameters": {
                    "building_to_network_snap_speed_m_per_min": 80,
                },
                "data_quality": {"population_without_usable_geometry": 3},
            }
        ),
        encoding="utf-8",
    )

    map_path = create_interactive_map(data_dir, output_dir)
    html = map_path.read_text(encoding="utf-8")
    encoded = re.search(r'const encoded = "([^"]+)";', html).group(1)
    payload = json.loads(base64.b64decode(encoded).decode("utf-8"))

    assert map_path.name == "interactive_map.html"
    assert "id=\"target\"" in html
    assert "id=\"threshold\"" in html
    assert "populationReached" in html
    assert payload["accessibility"]["features"][0]["properties"] == {
        "building_id": "building-1",
        "population": 12,
        "snap_distance_m": 25,
        "recreation_time_min": 4,
        "forest_fund_reference_time_min": 9,
    }
    assert payload["water"]["features"][0]["properties"] == {"water": "lake"}
    assert payload["summary"]["population_unlocated"] == 3
    assert "private local path" not in html
