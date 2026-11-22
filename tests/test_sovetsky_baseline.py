import geopandas as gpd
from shapely.geometry import LineString, Polygon

from green_blue.sovetsky_baseline import create_baseline_map


def _polygon(x1, y1, x2, y2):
    return Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def test_create_baseline_map_writes_map_and_layer_report(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed" / "baseline"
    raw_dir.mkdir()
    crs = "EPSG:32636"
    gpd.GeoDataFrame(
        {"name": ["test"]}, geometry=[_polygon(0, 0, 1000, 1000)], crs=crs
    ).to_file(raw_dir / "boundary.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"service_name": ["wood"]}, geometry=[_polygon(100, 100, 800, 800)], crs=crs
    ).to_file(raw_dir / "forest_fund.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"functional_zone": ["recreation", "residential"]},
        geometry=[_polygon(100, 100, 400, 400), _polygon(400, 400, 900, 900)],
        crs=crs,
    ).to_file(raw_dir / "functional_zones.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"kind": ["lake", "stream"]},
        geometry=[
            _polygon(600, 100, 800, 300),
            LineString([(0, 500), (1000, 500)]),
        ],
        crs=crs,
    ).to_file(raw_dir / "water.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"population": [10, 0]},
        geometry=[_polygon(450, 450, 470, 470), _polygon(700, 700, 720, 720)],
        crs=crs,
    ).to_file(raw_dir / "buildings_prepared.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"highway": ["residential"]},
        geometry=[LineString([(0, 250), (1000, 250)])],
        crs=crs,
    ).to_file(raw_dir / "roads.geojson", driver="GeoJSON")

    report = create_baseline_map(raw_dir, output_dir, "Test territory")

    assert (output_dir / "sovetsky_baseline.png").is_file()
    assert (output_dir / "baseline_map.json").is_file()
    assert report["layers"]["water"]["polygon_features"] == 1
    assert report["layers"]["water"]["linear_features"] == 1
    assert report["layers"]["buildings"]["features_with_positive_population_estimate"] == 1
