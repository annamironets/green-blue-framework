import csv
import hashlib
import zipfile

import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from green_blue.data_audit import audit_dataset


def test_audit_writes_inventory_and_reports_geometry_issues(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed" / "audit"
    raw_dir.mkdir()
    boundary = gpd.GeoDataFrame(
        {"name": ["test"]},
        geometry=[Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
        crs="EPSG:32636",
    )
    boundary.to_file(raw_dir / "boundary.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"value": [1, 2]},
        geometry=[
            Polygon([(1, 1), (2, 1), (2, 2), (1, 2)]),
            Polygon([(1, 1), (2, 1), (2, 2), (1, 2)]),
        ],
        crs="EPSG:32636",
    ).to_file(raw_dir / "sample.geojson", driver="GeoJSON")
    (raw_dir / "records.csv").write_text("id,value\n1,10\n", encoding="utf-8")
    graph = nx.Graph()
    graph.graph["crs"] = 32636
    graph.add_node("a", x=1, y=1)
    graph.add_node("b", x=2, y=2)
    graph.add_edge("a", "b", time_min=1.5)
    nx.write_graphml(graph, raw_dir / "walk.graphml")

    report = audit_dataset(raw_dir, output_dir, "test")

    assert report["summary"]["files_found"] == 4
    assert report["summary"]["files_read"] == 4
    assert (output_dir / "data_inventory.csv").is_file()
    assert (output_dir / "data_quality_report.json").is_file()
    assert (output_dir / "data_quality_report.md").is_file()
    duplicate_issue = next(
        issue for issue in report["issues"] if issue["code"] == "duplicate_geometries"
    )
    assert duplicate_issue["file"] == "sample.geojson"
    sample = next(item for item in report["inventory"] if item["file"] == "sample.geojson")
    assert sample["duplicate_geometries"] == 1


def test_audit_does_not_require_analysis_inputs_without_a_profile(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "notes.txt").write_text("user supplied context", encoding="utf-8")

    report = audit_dataset(raw_dir, tmp_path / "processed", "custom")

    assert report["summary"]["high_issues"] == 0
    assert report["readiness"] is None
    item = next(item for item in report["inventory"] if item["file"] == "notes.txt")
    assert item["sha256"] == hashlib.sha256(b"user supplied context").hexdigest()


def test_audit_reads_geopackage_layers_and_matches_registered_roles(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    boundary = gpd.GeoDataFrame(
        {"name": ["test"]},
        geometry=[Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
        crs="EPSG:32636",
    )
    green = gpd.GeoDataFrame(
        {"name": ["park"]},
        geometry=[Polygon([(1, 1), (2, 1), (2, 2), (1, 2)])],
        crs="EPSG:32636",
    )
    boundary.to_file(raw_dir / "study.gpkg", layer="study_boundary", driver="GPKG")
    green.to_file(raw_dir / "study.gpkg", layer="green_area", driver="GPKG", mode="a")
    register = tmp_path / "data_register.csv"
    with register.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["asset", "role", "owner", "license"])
        writer.writeheader()
        writer.writerows(
            [
                {
                    "asset": "study.gpkg#study_boundary",
                    "role": "study_boundary",
                    "owner": "municipality",
                    "license": "internal permission",
                },
                {
                    "asset": "study.gpkg#green_area",
                    "role": "public_green_access",
                    "owner": "municipality",
                    "license": "internal permission",
                },
            ]
        )

    report = audit_dataset(
        raw_dir,
        tmp_path / "processed",
        "custom",
        profile="green-access",
        registry_path=register,
    )

    assert report["summary"]["assets_total"] == 2
    assert report["readiness"]["ready"] is False
    assert report["readiness"]["missing_roles"] == [
        "buildings_population",
        "pedestrian_network",
    ]
    assert report["summary"]["high_issues"] == 0


def test_audit_reports_raster_properties_and_qgis_project_references(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raster_path = raw_dir / "surface.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=4,
        height=3,
        count=1,
        dtype="uint8",
        crs="EPSG:32636",
        transform=from_origin(500000, 6700000, 10, 10),
        nodata=0,
    ) as dataset:
        dataset.write(np.ones((3, 4), dtype="uint8"), 1)

    qgs_content = (
        "<qgis><projectlayers><maplayer><layername>surface</layername>"
        "<datasource>surface.tif</datasource><provider>gdal</provider>"
        "</maplayer></projectlayers></qgis>"
    )
    with zipfile.ZipFile(raw_dir / "project.qgz", "w") as archive:
        archive.writestr("project.qgs", qgs_content)

    report = audit_dataset(raw_dir, tmp_path / "processed", "custom")
    raster = next(item for item in report["inventory"] if item["file"] == "surface.tif")
    project = next(item for item in report["inventory"] if item["file"] == "project.qgz")

    assert raster["crs"] == "EPSG:32636"
    assert raster["width"] == 4
    assert raster["height"] == 3
    assert raster["band_count"] == 1
    assert project["records"] == 1
    assert project["inspection_scope"] is not None
    assert project["inspection_error"] is None
