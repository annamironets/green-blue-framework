import geopandas as gpd
import networkx as nx
import pytest
from shapely.geometry import GeometryCollection, LineString, Point, Polygon

from green_blue.sovetsky import (
    _build_time_graph,
    _geometry_parts,
    _make_origin_points,
    _summarize_access,
)


def test_geometry_parts_extracts_polygonal_parts_from_collection():
    polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    line = LineString([(0, 0), (1, 1)])

    result = _geometry_parts(
        GeometryCollection([polygon, line]),
        {"Polygon", "MultiPolygon"},
    )

    assert result == [polygon]


def test_summarize_access_keeps_unlocated_population_in_denominator():
    access = gpd.GeoDataFrame(
        {"population": [100.0, 40.0], "minutes": [4.9, 10.1]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:32636",
    )

    result = _summarize_access(
        access=access,
        time_column="minutes",
        target_name="recreation",
        population_total=150.0,
        population_unlocated=10.0,
        thresholds_min=(5.0, 10.0),
    )

    assert result[0]["population_reached"] == 100.0
    assert result[0]["population_share_percent"] == pytest.approx(100 / 150 * 100)
    assert result[0]["population_unlocated"] == 10.0
    assert result[1]["population_reached"] == 100.0


def test_origin_points_keep_attributes_aligned_after_rows_are_filtered():
    buildings = gpd.GeoDataFrame(
        {
            "building_id": ["first", "third"],
            "population": [10.0, 30.0],
        },
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(10, 0), (11, 0), (11, 1), (10, 1)]),
        ],
        index=[0, 2],
        crs="EPSG:32636",
    )

    origins = _make_origin_points(buildings)

    assert origins["building_id"].tolist() == ["first", "third"]
    assert origins["population"].tolist() == [10.0, 30.0]
    assert origins.geometry.x.tolist() == [0.5, 10.5]


def test_build_time_graph_reprojects_nodes_and_uses_fastest_parallel_edge(tmp_path):
    source_graph = nx.MultiDiGraph()
    source_graph.graph["crs"] = 32635
    source_graph.add_node("a", x=500000, y=6700000)
    source_graph.add_node("b", x=500100, y=6700000)
    source_graph.add_edge("a", "b", time_min=3.0)
    source_graph.add_edge("a", "b", time_min=2.0)
    graphml_path = tmp_path / "walking.graphml"
    nx.write_graphml(source_graph, graphml_path)

    graph, nodes, summary = _build_time_graph(
        graphml_path,
        target_crs=gpd.GeoSeries([], crs="EPSG:32636").crs,
        study_area=Polygon(
            [
                (400000, 6600000),
                (600000, 6600000),
                (600000, 6800000),
                (400000, 6800000),
            ]
        ),
    )

    assert graph["a"]["b"]["time_min"] == 2.0
    assert nodes.crs.to_epsg() == 32636
    assert nodes.loc[nodes["node_id"] == "a"].geometry.iloc[0].x != 500000
    assert summary["components"] == 1
