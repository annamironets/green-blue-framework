from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import CRS, Transformer
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_FILE = PROJECT_DIR / "configs" / "sovetsky.json"
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "sovetsky" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "sovetsky" / "processed" / "green_blue_results"
DEFAULT_THRESHOLDS_MIN = (5.0, 10.0, 15.0)
DEFAULT_SNAP_WALKING_SPEED_M_PER_MIN = 80.0
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
POLYGON_TYPES = {"Polygon", "MultiPolygon"}
LINE_TYPES = {"LineString", "MultiLineString"}


def _read_layer(path: Path, name: str) -> tuple[gpd.GeoDataFrame, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден слой '{name}': {path}")
    with path.open("rb") as source:
        if source.read(120).startswith(LFS_POINTER_PREFIX):
            raise RuntimeError(
                f"'{path.name}' остался указателем Git LFS. "
                "Восстановите данные командой 'git lfs pull'."
            )

    layer = gpd.read_file(path)
    if layer.empty:
        raise ValueError(f"Слой '{name}' пуст.")
    if layer.crs is None:
        raise ValueError(f"У слоя '{name}' не задана CRS.")
    if layer.geometry.isna().all():
        raise ValueError(f"В слое '{name}' нет геометрий.")

    invalid_count = int((~layer.geometry.is_valid).sum())
    layer = layer.copy()
    layer.geometry = layer.geometry.make_valid()
    return layer, invalid_count


def _clip_layer(
    layer: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    target_crs: CRS,
) -> gpd.GeoDataFrame:
    projected = layer.to_crs(target_crs)
    clipped = gpd.clip(projected, boundary)
    return clipped.loc[clipped.geometry.notna() & ~clipped.geometry.is_empty].copy()


def _geometry_parts(
    geometry: BaseGeometry | None,
    allowed_types: set[str],
) -> list[BaseGeometry]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type in allowed_types:
        return [geometry]
    if geometry.geom_type in {"GeometryCollection", "MultiPolygon", "MultiLineString"}:
        parts: list[BaseGeometry] = []
        for part in geometry.geoms:
            parts.extend(_geometry_parts(part, allowed_types))
        return parts
    return []


def _select_geometry_types(
    layer: gpd.GeoDataFrame,
    allowed_types: set[str],
) -> gpd.GeoDataFrame:
    geometry_column = layer.geometry.name
    rows = []
    for _, row in layer.iterrows():
        for geometry in _geometry_parts(row[geometry_column], allowed_types):
            attributes = row.drop(labels=[geometry_column]).to_dict()
            attributes[geometry_column] = geometry
            rows.append(attributes)
    if not rows:
        return gpd.GeoDataFrame(
            columns=[*layer.columns],
            geometry=geometry_column,
            crs=layer.crs,
        )
    return gpd.GeoDataFrame(rows, geometry=geometry_column, crs=layer.crs)


def _make_origin_points(buildings: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "building_id": buildings["building_id"].to_numpy(),
            "population": buildings["population"].to_numpy(),
        },
        geometry=buildings.geometry.representative_point().reset_index(drop=True),
        crs=buildings.crs,
    )


def _load_sovetsky_layers(data_dir: Path) -> dict:
    boundary_source, boundary_repairs = _read_layer(
        data_dir / "boundary.geojson", "boundary"
    )
    if not boundary_source.geometry.geom_type.isin(POLYGON_TYPES).all():
        raise ValueError("Граница исследования должна содержать только полигоны.")

    boundary_crs = CRS.from_user_input(boundary_source.crs)
    boundary_geometry = boundary_source.geometry.union_all()
    boundary = gpd.GeoDataFrame(
        {"name": ["Советское городское поселение"]},
        geometry=[boundary_geometry],
        crs=boundary_crs,
    )

    forest_source, forest_repairs = _read_layer(
        data_dir / "forest_fund.geojson", "forest_fund"
    )
    forest_fund = _select_geometry_types(
        _clip_layer(forest_source, boundary, boundary_crs),
        POLYGON_TYPES,
    )
    if forest_fund.empty:
        raise ValueError("После обрезки в границе не осталось полигонов лесного фонда.")

    zones_source, zones_repairs = _read_layer(
        data_dir / "functional_zones.geojson", "functional_zones"
    )
    if "functional_zone" not in zones_source.columns:
        raise ValueError(
            "В functional_zones.geojson отсутствует поле 'functional_zone'."
        )
    zones = _clip_layer(zones_source, boundary, boundary_crs)
    recreation_zones = _select_geometry_types(
        zones.loc[zones["functional_zone"].eq("recreation")].copy(),
        POLYGON_TYPES,
    )
    if recreation_zones.empty:
        raise ValueError("В functional_zones.geojson не найдены зоны recreation.")

    water_source, water_repairs = _read_layer(data_dir / "water.geojson", "water")
    water = _clip_layer(water_source, boundary, boundary_crs)
    water_points_excluded = int(water.geom_type.eq("Point").sum())
    water_bodies = _select_geometry_types(water, POLYGON_TYPES)
    waterways = _select_geometry_types(water, LINE_TYPES)
    if water_bodies.empty and waterways.empty:
        raise ValueError("В water.geojson нет водных полигонов или линейных объектов.")

    buildings_source, building_repairs = _read_layer(
        data_dir / "buildings_prepared.geojson", "buildings_prepared"
    )
    buildings_source = buildings_source.to_crs(boundary_crs)
    if "population" not in buildings_source.columns:
        raise ValueError(
            "В buildings_prepared.geojson отсутствует поле 'population'."
        )

    buildings_source = buildings_source.copy()
    buildings_source["population"] = pd.to_numeric(
        buildings_source["population"], errors="coerce"
    )
    if buildings_source["population"].isna().any():
        raise ValueError("Поле buildings.population должно содержать числа.")
    if buildings_source["population"].lt(0).any():
        raise ValueError("Оценка населения в здании не может быть отрицательной.")
    buildings_source["building_id"] = buildings_source.index.astype(str)

    unknown_geometry = (
        buildings_source.geometry.isna()
        | buildings_source.geometry.is_empty
    )
    known_geometry = ~unknown_geometry
    inside_boundary = known_geometry & buildings_source.geometry.intersects(
        boundary_geometry
    )
    outside_boundary = known_geometry & ~inside_boundary
    buildings_in_boundary = gpd.clip(
        buildings_source.loc[inside_boundary].copy(),
        boundary,
    )
    clipped_empty = buildings_in_boundary.geometry.is_empty
    located_buildings = buildings_in_boundary.loc[~clipped_empty].copy()

    population_total = float(
        buildings_source.loc[inside_boundary | unknown_geometry, "population"].sum()
    )
    unlocated_population = float(
        buildings_source.loc[unknown_geometry, "population"].sum()
        + buildings_in_boundary.loc[clipped_empty, "population"].sum()
    )
    if population_total <= 0:
        raise ValueError("В границе исследования нет положительной оценки населения.")
    if located_buildings.empty:
        raise ValueError("Нет зданий с геометрией внутри границы исследования.")

    origins = _make_origin_points(located_buildings)

    population_reference = None
    if "population" in boundary_source.columns:
        reference = pd.to_numeric(
            boundary_source["population"], errors="coerce"
        ).dropna()
        if not reference.empty:
            population_reference = float(reference.iloc[0])

    return {
        "boundary": boundary,
        "boundary_geometry": boundary_geometry,
        "boundary_crs": boundary_crs,
        "forest_fund": forest_fund,
        "recreation_zones": recreation_zones,
        "water_bodies": water_bodies,
        "waterways": waterways,
        "water_points_excluded": water_points_excluded,
        "origins": origins,
        "population_total": population_total,
        "population_unlocated": unlocated_population,
        "population_excluded_outside": float(
            buildings_source.loc[outside_boundary, "population"].sum()
        ),
        "unlocated_building_count": int(
            unknown_geometry.sum() + clipped_empty.sum()
        ),
        "boundary_population_reference": population_reference,
        "geometry_repairs": {
            "boundary": boundary_repairs,
            "forest_fund": forest_repairs,
            "functional_zones": zones_repairs,
            "water": water_repairs,
            "buildings_prepared": building_repairs,
        },
    }


def _build_time_graph(
    graphml_path: Path,
    target_crs: CRS,
    study_area: BaseGeometry,
) -> tuple[nx.Graph, gpd.GeoDataFrame, dict]:
    if not graphml_path.is_file():
        raise FileNotFoundError(f"Не найден пешеходный граф: {graphml_path}")
    with graphml_path.open("rb") as source:
        if source.read(120).startswith(LFS_POINTER_PREFIX):
            raise RuntimeError(
                f"'{graphml_path.name}' остался указателем Git LFS. "
                "Восстановите данные командой 'git lfs pull'."
            )

    source_graph = nx.read_graphml(graphml_path)
    graph_crs_value = source_graph.graph.get("crs")
    if graph_crs_value is None:
        raise ValueError("В GraphML не задана CRS графа.")
    source_crs = CRS.from_user_input(graph_crs_value)
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)

    node_rows = []
    for node_id, attributes in source_graph.nodes(data=True):
        if "x" not in attributes or "y" not in attributes:
            raise ValueError(f"У узла графа {node_id} отсутствуют координаты x/y.")
        x, y = transformer.transform(float(attributes["x"]), float(attributes["y"]))
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"У узла графа {node_id} некорректные координаты.")
        node_rows.append({"node_id": node_id, "geometry": Point(x, y)})

    nodes = gpd.GeoDataFrame(node_rows, geometry="geometry", crs=target_crs)
    time_graph = nx.Graph()
    time_graph.add_nodes_from(source_graph.nodes)
    for start, end, attributes in source_graph.edges(data=True):
        if "time_min" not in attributes:
            raise ValueError(
                f"У ребра графа {start}—{end} отсутствует вес 'time_min'."
            )
        weight = float(attributes["time_min"])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Некорректное время пути на ребре {start}—{end}.")
        if (
            not time_graph.has_edge(start, end)
            or weight < time_graph[start][end]["time_min"]
        ):
            time_graph.add_edge(start, end, time_min=weight)

    if time_graph.number_of_nodes() == 0 or time_graph.number_of_edges() == 0:
        raise ValueError("Пешеходный граф не содержит узлов или рёбер.")

    boundary_nodes = int(nodes.geometry.map(study_area.covers).sum())
    return time_graph, nodes, {
        "source_crs": source_crs.to_string(),
        "target_crs": target_crs.to_string(),
        "directionality": "undirected; fastest time_min used for parallel node pairs",
        "nodes": time_graph.number_of_nodes(),
        "edges": time_graph.number_of_edges(),
        "components": nx.number_connected_components(time_graph),
        "nodes_within_study_area": boundary_nodes,
    }


def _target_access_times(
    graph: nx.Graph,
    network_nodes: gpd.GeoDataFrame,
    origins: gpd.GeoDataFrame,
    target_geometry: BaseGeometry,
    target_name: str,
    snap_speed_m_per_min: float,
) -> gpd.GeoDataFrame:
    target_node_ids = [
        row.node_id
        for row in network_nodes.itertuples()
        if target_geometry.covers(row.geometry)
    ]
    if not target_node_ids:
        raise ValueError(
            f"В пешеходном графе нет узлов внутри целевого слоя '{target_name}'."
        )

    network_times = nx.multi_source_dijkstra_path_length(
        graph,
        target_node_ids,
        weight="time_min",
    )
    nearest = gpd.sjoin_nearest(
        origins,
        network_nodes[["node_id", "geometry"]],
        how="left",
        distance_col="snap_distance_m",
    )
    nearest["_node_sort"] = nearest["node_id"].astype(str)
    nearest = (
        nearest.sort_values(
            ["building_id", "snap_distance_m", "_node_sort"],
            kind="stable",
        )
        .drop_duplicates("building_id")
        .drop(columns=["index_right", "_node_sort"])
    )
    nearest["network_time_min"] = nearest["node_id"].map(network_times)
    nearest["walking_time_min"] = (
        nearest["network_time_min"]
        + nearest["snap_distance_m"] / snap_speed_m_per_min
    )
    nearest["target_layer"] = target_name
    return gpd.GeoDataFrame(nearest, geometry="geometry", crs=origins.crs)


def _summarize_access(
    access: gpd.GeoDataFrame,
    time_column: str,
    target_name: str,
    population_total: float,
    population_unlocated: float,
    thresholds_min: tuple[float, ...],
) -> list[dict]:
    rows = []
    for threshold in thresholds_min:
        reached = access[time_column].notna() & access[time_column].le(threshold)
        reached_population = float(access.loc[reached, "population"].sum())
        rows.append(
            {
                "target_layer": target_name,
                "threshold_min": threshold,
                "population_total": population_total,
                "population_located": float(access["population"].sum()),
                "population_unlocated": population_unlocated,
                "population_reached": reached_population,
                "population_share_percent": (
                    reached_population / population_total * 100
                    if population_total
                    else 0.0
                ),
                "buildings_reached": int(reached.sum()),
            }
        )
    return rows


def _area_km2(geometry: BaseGeometry) -> float:
    return float(geometry.area / 1_000_000)


def _tag_framework_layer(
    layer: gpd.GeoDataFrame,
    element_type: str,
    source_layer: str,
    interpretation: str,
) -> gpd.GeoDataFrame:
    result = gpd.GeoDataFrame(
        {
            "element_type": [element_type] * len(layer),
            "source_layer": [source_layer] * len(layer),
            "interpretation": [interpretation] * len(layer),
        },
        geometry=layer.geometry,
        crs=layer.crs,
    )
    return result


def _write_geojson(layer: gpd.GeoDataFrame, output_path: Path) -> None:
    export_layer = layer.to_crs("EPSG:4326")
    export_layer.geometry = export_layer.geometry.make_valid()
    export_layer = export_layer.loc[
        export_layer.geometry.notna() & ~export_layer.geometry.is_empty
    ]
    export_layer.to_file(
        output_path,
        driver="GeoJSON",
        index=False,
        encoding="utf-8",
    )


def _save_map(
    layers: dict,
    access: gpd.GeoDataFrame,
    output_path: Path,
    display_threshold_min: float,
) -> None:
    fig, axis = plt.subplots(figsize=(11, 10))
    layers["forest_fund"].plot(
        ax=axis,
        color="#4d7a43",
        edgecolor="#385d31",
        linewidth=0.15,
        alpha=0.75,
    )
    layers["recreation_zones"].plot(
        ax=axis,
        color="#9acb74",
        edgecolor="#6c984e",
        linewidth=0.2,
        alpha=0.45,
    )
    if not layers["water_bodies"].empty:
        layers["water_bodies"].plot(
            ax=axis,
            color="#4b9ed8",
            edgecolor="#2777ae",
            linewidth=0.2,
            alpha=0.85,
        )
    if not layers["waterways"].empty:
        layers["waterways"].plot(
            ax=axis,
            color="#267eb5",
            linewidth=0.55,
            alpha=0.9,
        )

    threshold_column = f"recreation_within_{display_threshold_min:g}_min"
    served = access[access[threshold_column]]
    not_served = access[~access[threshold_column]]
    if not not_served.empty:
        axis.scatter(
            not_served.geometry.x,
            not_served.geometry.y,
            color="#c64747",
            edgecolors="white",
            linewidths=0.25,
            s=8,
            alpha=0.85,
            zorder=5,
        )
    if not served.empty:
        axis.scatter(
            served.geometry.x,
            served.geometry.y,
            color="#287a47",
            edgecolors="white",
            linewidths=0.25,
            s=8,
            alpha=0.85,
            zorder=6,
        )
    layers["boundary"].boundary.plot(
        ax=axis,
        color="#222222",
        linewidth=0.8,
        zorder=7,
    )
    axis.set_title(
        "Советское городское поселение: водно-зелёная структура\n"
        f"и сетевой доступ к зонам recreation за {display_threshold_min:g} мин."
    )
    axis.set_axis_off()
    axis.legend(
        handles=[
            Patch(facecolor="#4d7a43", label="Лесной фонд (исходный слой)"),
            Patch(facecolor="#9acb74", label="Функциональные зоны recreation"),
            Patch(facecolor="#4b9ed8", label="Водные объекты"),
            Line2D([0], [0], color="#267eb5", label="Линейные водные объекты"),
            Patch(facecolor="#287a47", label="Здание в пределах заданного времени"),
            Patch(facecolor="#c64747", label="Здание за пределами заданного времени"),
        ],
        loc="lower left",
        frameon=True,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    thresholds_min: Iterable[float] = DEFAULT_THRESHOLDS_MIN,
    snap_speed_m_per_min: float = DEFAULT_SNAP_WALKING_SPEED_M_PER_MIN,
    territory_name: str = "Советское городское поселение",
) -> dict:
    thresholds = tuple(float(value) for value in thresholds_min)
    if not thresholds or any(
        not math.isfinite(value) or value <= 0 for value in thresholds
    ):
        raise ValueError("Пороговые времена должны быть положительными числами.")
    if tuple(sorted(set(thresholds))) != thresholds:
        raise ValueError("Пороговые времена должны быть уникальными и возрастающими.")
    if not math.isfinite(snap_speed_m_per_min) or snap_speed_m_per_min <= 0:
        raise ValueError("Скорость для привязки к сети должна быть больше нуля.")

    layers = _load_sovetsky_layers(data_dir)
    graph, network_nodes, graph_summary = _build_time_graph(
        data_dir / "sovetsky_walk.graphml",
        layers["boundary_crs"],
        layers["boundary_geometry"],
    )

    forest_geometry = layers["forest_fund"].geometry.union_all()
    recreation_geometry = layers["recreation_zones"].geometry.union_all()
    water_geometry = (
        layers["water_bodies"].geometry.union_all()
        if not layers["water_bodies"].empty
        else Point().buffer(0)
    )

    recreation_access = _target_access_times(
        graph,
        network_nodes,
        layers["origins"],
        recreation_geometry,
        "functional_recreation",
        snap_speed_m_per_min,
    )
    forest_access = _target_access_times(
        graph,
        network_nodes,
        layers["origins"],
        forest_geometry,
        "forest_fund_reference",
        snap_speed_m_per_min,
    )
    access = recreation_access[
        ["building_id", "population", "snap_distance_m", "walking_time_min", "geometry"]
    ].rename(columns={"walking_time_min": "recreation_time_min"})
    access = access.set_index("building_id").join(
        forest_access.set_index("building_id")["walking_time_min"].rename(
            "forest_fund_reference_time_min"
        )
    ).reset_index()
    for threshold in thresholds:
        access[f"recreation_within_{threshold:g}_min"] = (
            access["recreation_time_min"].notna()
            & access["recreation_time_min"].le(threshold)
        )
        access[f"forest_reference_within_{threshold:g}_min"] = (
            access["forest_fund_reference_time_min"].notna()
            & access["forest_fund_reference_time_min"].le(threshold)
        )

    accessibility_rows = _summarize_access(
        access,
        "recreation_time_min",
        "functional_recreation",
        layers["population_total"],
        layers["population_unlocated"],
        thresholds,
    )
    accessibility_rows.extend(
        _summarize_access(
            access,
            "forest_fund_reference_time_min",
            "forest_fund_reference",
            layers["population_total"],
            layers["population_unlocated"],
            thresholds,
        )
    )
    accessibility = pd.DataFrame(accessibility_rows)

    green_union = forest_geometry.union(recreation_geometry)
    green_blue_union = green_union.union(water_geometry)
    waterway_length_km = float(
        layers["waterways"].geometry.length.sum() / 1_000
    )
    boundary_area_km2 = _area_km2(layers["boundary"].geometry.iloc[0])
    summary = {
        "study_area": {
            "name": territory_name,
            "boundary_source": str(data_dir / "boundary.geojson"),
            "crs": layers["boundary_crs"].to_string(),
            "area_km2": boundary_area_km2,
            "population_reference_from_boundary": layers[
                "boundary_population_reference"
            ],
            "building_population_estimate_in_boundary": layers["population_total"],
            "population_estimate_difference": (
                layers["population_total"]
                - layers["boundary_population_reference"]
                if layers["boundary_population_reference"] is not None
                else None
            ),
        },
        "areas": {
            "forest_fund_union_km2": _area_km2(forest_geometry),
            "recreation_zone_union_km2": _area_km2(recreation_geometry),
            "forest_recreation_overlap_km2": _area_km2(
                forest_geometry.intersection(recreation_geometry)
            ),
            "water_body_union_km2": _area_km2(water_geometry),
            "green_union_km2": _area_km2(green_union),
            "green_blue_union_km2": _area_km2(green_blue_union),
            "waterway_length_km": waterway_length_km,
        },
        "walking_network": graph_summary,
        "parameters": {
            "access_thresholds_min": list(thresholds),
            "building_to_network_snap_speed_m_per_min": snap_speed_m_per_min,
            "network_edge_weight": "time_min",
            "network_directionality": (
                "Undirected walking graph; fastest time_min used for parallel edges."
            ),
            "primary_access_target": "functional_zone == 'recreation'",
        },
        "data_quality": {
            "repaired_invalid_geometry_feature_counts": layers["geometry_repairs"],
            "buildings_without_usable_geometry": layers["unlocated_building_count"],
            "population_without_usable_geometry": layers["population_unlocated"],
            "population_excluded_outside_boundary": layers[
                "population_excluded_outside"
            ],
            "water_points_excluded_from_framework": layers[
                "water_points_excluded"
            ],
        },
        "accessibility": accessibility_rows,
        "interpretation": {
            "recreation_zone_access": (
                "Network travel time to nodes inside the mapped recreation functional "
                "zones; this is not confirmation of public entrances or legal access."
            ),
            "forest_fund_access": (
                "Comparison to the forest-fund layer only; public access and actual "
                "vegetation were not independently verified."
            ),
            "thresholds": (
                "5/10/15-minute values are sensitivity scenarios, not planning standards."
            ),
            "runoff": (
                "Not calculated: the available layers do not provide verified land cover, "
                "soil infiltration, rainfall event, or drainage capacity."
            ),
            "new_corridors": (
                "Not generated: land-cover suitability, ownership, and engineering "
                "constraints are not yet available for defensible siting."
            ),
        },
        "inputs": [
            "boundary.geojson",
            "forest_fund.geojson",
            "functional_zones.geojson",
            "water.geojson",
            "buildings_prepared.geojson",
            "sovetsky_walk.graphml",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    framework_layers = [
        _tag_framework_layer(
            layers["forest_fund"],
            "forest_fund",
            "forest_fund.geojson",
            "Existing mapped forest-fund area; not a canopy classification.",
        ),
        _tag_framework_layer(
            layers["recreation_zones"],
            "functional_recreation",
            "functional_zones.geojson",
            "Mapped recreation designation; not verified public park access.",
        ),
        _tag_framework_layer(
            layers["water_bodies"],
            "water_body",
            "water.geojson",
            "Water polygons clipped to the municipal boundary.",
        ),
        _tag_framework_layer(
            layers["waterways"],
            "waterway",
            "water.geojson",
            "Linear water features clipped to the municipal boundary.",
        ),
    ]
    framework = gpd.GeoDataFrame(
        pd.concat(framework_layers, ignore_index=True),
        geometry="geometry",
        crs=layers["boundary_crs"],
    )

    _write_geojson(framework, output_dir / "green_blue_framework.geojson")
    _write_geojson(layers["forest_fund"], output_dir / "forest_fund_clipped.geojson")
    _write_geojson(
        layers["recreation_zones"],
        output_dir / "recreation_zones_clipped.geojson",
    )
    _write_geojson(layers["water_bodies"], output_dir / "water_bodies.geojson")
    _write_geojson(layers["waterways"], output_dir / "waterways.geojson")
    _write_geojson(access, output_dir / "residential_access.geojson")
    accessibility.to_csv(
        output_dir / "accessibility_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _save_map(
        layers,
        access,
        output_dir / "green_blue_framework.png",
        display_threshold_min=min(thresholds, key=lambda value: abs(value - 10.0)),
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a baseline green-blue framework map for Sovetsky."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_FILE)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--thresholds-min",
        type=float,
        nargs="+",
        help="Walking-time sensitivity thresholds in minutes.",
    )
    parser.add_argument(
        "--snap-speed-m-per-min",
        type=float,
        help="Assumed walking speed for straight-line building-to-network snapping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"Не найдена конфигурация территории: {args.config}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Конфигурация должна быть JSON-объектом: {args.config}")

    data_dir = (
        args.data_dir
        if args.data_dir is not None
        else PROJECT_DIR / config.get("data_dir", "data/sovetsky/raw")
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else PROJECT_DIR
        / config.get("output_dir", "data/sovetsky/processed/green_blue_results")
    )
    thresholds_min = (
        args.thresholds_min
        if args.thresholds_min is not None
        else config.get("thresholds_min", DEFAULT_THRESHOLDS_MIN)
    )
    snap_speed_m_per_min = (
        args.snap_speed_m_per_min
        if args.snap_speed_m_per_min is not None
        else config.get(
            "snap_speed_m_per_min",
            DEFAULT_SNAP_WALKING_SPEED_M_PER_MIN,
        )
    )
    summary = run_analysis(
        data_dir=data_dir,
        output_dir=output_dir,
        thresholds_min=thresholds_min,
        snap_speed_m_per_min=snap_speed_m_per_min,
        territory_name=config.get(
            "territory_name",
            "Советское городское поселение",
        ),
    )
    print(f"Расчёт завершён. Результаты: {output_dir.resolve()}")
    print(
        "Площадь лесного фонда: "
        f"{summary['areas']['forest_fund_union_km2']:,.2f} км2"
    )
    print(
        "Площадь водных полигонов: "
        f"{summary['areas']['water_body_union_km2']:,.2f} км2"
    )
    for row in summary["accessibility"]:
        if row["target_layer"] == "functional_recreation":
            print(
                f"Зоны recreation, {row['threshold_min']:g} мин: "
                f"{row['population_share_percent']:.1f}% оценочного населения"
            )


if __name__ == "__main__":
    main()
