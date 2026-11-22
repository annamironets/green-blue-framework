from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
from pyproj import CRS


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "sovetsky" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "sovetsky" / "processed" / "baseline_map"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
ZONE_COLORS = {
    "recreation": "#a8cf8a",
    "residential": "#f0d7a1",
    "agriculture": "#e9e1bd",
    "business": "#d4b69c",
    "industrial": "#b9b9b9",
    "transport": "#a5a9ae",
    "special": "#d1c2dc",
}


def _read_vector(path: Path) -> gpd.GeoDataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден исходный слой: {path}")
    with path.open("rb") as source:
        if source.read(120).startswith(LFS_POINTER_PREFIX):
            raise RuntimeError(f"Вместо данных найден указатель Git LFS: {path.name}")
    layer = gpd.read_file(path)
    if layer.crs is None:
        raise ValueError(f"У слоя {path.name} не указана CRS.")
    return layer


def _usable_geometries(layer: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, int]]:
    geometry = layer.geometry
    valid_rows = [
        item is not None and not pd.isna(item) and not item.is_empty
        for item in geometry
    ]
    usable = layer.loc[valid_rows].copy()
    invalid_count = int((~usable.geometry.is_valid).sum())
    if invalid_count:
        usable.geometry = usable.geometry.make_valid()
    return usable, {
        "input_features": int(len(layer)),
        "missing_or_empty_features": int(len(layer) - len(usable)),
        "invalid_features_repaired_in_memory": invalid_count,
    }


def _prepare_layer(
    path: Path,
    boundary: gpd.GeoDataFrame,
    allowed_types: set[str] | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, int]]:
    source = _read_vector(path)
    usable, quality = _usable_geometries(source)
    projected = usable.to_crs(boundary.crs)
    clipped = gpd.clip(projected, boundary)
    clipped = clipped.loc[clipped.geometry.notna() & ~clipped.geometry.is_empty].copy()
    if allowed_types is not None:
        clipped = clipped.loc[clipped.geom_type.isin(allowed_types)].copy()
    quality["features_after_clip"] = int(len(clipped))
    return clipped, quality


def _draw_north_arrow(axis: Any, x: float, y: float, height: float) -> None:
    axis.annotate(
        "N",
        xy=(x, y + height),
        xytext=(x, y),
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-|>", "color": "#27333a", "lw": 1.4},
        fontsize=10,
        fontweight="bold",
        zorder=20,
    )


def _draw_scale_bar(axis: Any, x: float, y: float, length_m: float) -> None:
    axis.plot([x, x + length_m], [y, y], color="#27333a", linewidth=2.2, zorder=20)
    axis.plot([x, x], [y - length_m * 0.007, y + length_m * 0.007], color="#27333a")
    axis.plot(
        [x + length_m, x + length_m],
        [y - length_m * 0.007, y + length_m * 0.007],
        color="#27333a",
    )
    label = f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m"
    axis.text(
        x + length_m / 2,
        y + length_m * 0.025,
        label,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#27333a",
    )


def create_baseline_map(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    territory_name: str = "Советское городское поселение",
) -> dict[str, Any]:
    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    boundary_source = _read_vector(data_dir / "boundary.geojson")
    boundary, boundary_quality = _usable_geometries(boundary_source)
    if boundary.empty or not boundary.geometry.geom_type.isin(
        {"Polygon", "MultiPolygon"}
    ).all():
        raise ValueError("Граница должна содержать хотя бы один валидный полигон.")
    boundary_crs = CRS.from_user_input(boundary.crs)
    boundary = gpd.GeoDataFrame(
        {"name": [territory_name]},
        geometry=[boundary.geometry.union_all()],
        crs=boundary_crs,
    )

    forest, forest_quality = _prepare_layer(
        data_dir / "forest_fund.geojson", boundary, {"Polygon", "MultiPolygon"}
    )
    zones, zones_quality = _prepare_layer(
        data_dir / "functional_zones.geojson", boundary, {"Polygon", "MultiPolygon"}
    )
    water, water_quality = _prepare_layer(data_dir / "water.geojson", boundary)
    water_bodies = water.loc[water.geom_type.isin({"Polygon", "MultiPolygon"})]
    waterways = water.loc[water.geom_type.isin({"LineString", "MultiLineString"})]
    buildings, buildings_quality = _prepare_layer(
        data_dir / "buildings_prepared.geojson",
        boundary,
        {"Polygon", "MultiPolygon"},
    )
    if "population" in buildings:
        population = pd.to_numeric(buildings["population"], errors="coerce").fillna(0)
        populated_buildings = buildings.loc[population.gt(0)]
        buildings_quality["features_with_positive_population_estimate"] = int(
            len(populated_buildings)
        )
    else:
        populated_buildings = buildings.iloc[0:0]
        buildings_quality["features_with_positive_population_estimate"] = 0
    roads, roads_quality = _prepare_layer(
        data_dir / "roads.geojson",
        boundary,
        {"LineString", "MultiLineString"},
    )

    min_x, min_y, max_x, max_y = boundary.total_bounds
    width = max_x - min_x
    height = max_y - min_y
    output_dir.mkdir(parents=True, exist_ok=True)
    map_path = output_dir / "sovetsky_baseline.png"
    report_path = output_dir / "baseline_map.json"

    fig, axis = plt.subplots(figsize=(12, 12))
    axis.set_facecolor("#f8f8f4")
    boundary.plot(ax=axis, color="#f8f8f4", edgecolor="none", zorder=0)

    for zone_name, color in ZONE_COLORS.items():
        subset = zones.loc[zones["functional_zone"].eq(zone_name)] if "functional_zone" in zones else zones.iloc[0:0]
        if not subset.empty:
            subset.plot(
                ax=axis,
                color=color,
                edgecolor="#ffffff",
                linewidth=0.1,
                alpha=0.58,
                zorder=1,
            )
    forest.plot(
        ax=axis,
        color="#477a43",
        edgecolor="#355f35",
        linewidth=0.12,
        alpha=0.78,
        zorder=2,
    )
    if not buildings.empty:
        buildings.plot(
            ax=axis,
            color="#4d4d4d",
            edgecolor="none",
            alpha=0.5,
            zorder=3,
        )
    if not roads.empty:
        roads.plot(
            ax=axis,
            color="#777a7b",
            linewidth=0.35,
            alpha=0.55,
            zorder=4,
        )
    if not water_bodies.empty:
        water_bodies.plot(
            ax=axis,
            color="#55a5d5",
            edgecolor="#2b78a8",
            linewidth=0.18,
            alpha=0.9,
            zorder=5,
        )
    if not waterways.empty:
        waterways.plot(
            ax=axis,
            color="#1879b4",
            linewidth=0.75,
            alpha=0.95,
            zorder=6,
        )
    boundary.boundary.plot(ax=axis, color="#263238", linewidth=0.9, zorder=8)

    if not populated_buildings.empty:
        points = populated_buildings.geometry.representative_point()
        axis.scatter(
            points.x,
            points.y,
            s=4,
            color="#263238",
            alpha=0.65,
            linewidths=0,
            zorder=9,
        )

    _draw_north_arrow(axis, min_x + width * 0.95, min_y + height * 0.88, height * 0.045)
    _draw_scale_bar(axis, min_x + width * 0.73, min_y + height * 0.035, width * 0.1)
    axis.set_xlim(min_x - width * 0.025, max_x + width * 0.025)
    axis.set_ylim(min_y - height * 0.025, max_y + height * 0.025)
    axis.set_aspect("equal", adjustable="box")
    axis.set_axis_off()
    axis.set_title(
        f"{territory_name}: базовая схема существующих слоёв",
        fontsize=16,
        pad=18,
    )
    axis.text(
        0.5,
        -0.035,
        "Справочная визуализация исходных GIS-данных; не является картой юридического "
        "статуса, общественного доступа или инженерной пригодности.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="#42484b",
    )
    legend_handles = [
        Patch(facecolor="#477a43", label="Лесной фонд (не фактический покров)"),
        Patch(facecolor=ZONE_COLORS["recreation"], label="Зона recreation"),
        Patch(facecolor=ZONE_COLORS["residential"], label="Зона residential"),
        Patch(facecolor=ZONE_COLORS["agriculture"], label="Зона agriculture"),
        Patch(facecolor=ZONE_COLORS["business"], label="Зона business"),
        Patch(facecolor=ZONE_COLORS["industrial"], label="Зона industrial"),
        Patch(facecolor=ZONE_COLORS["transport"], label="Зона transport"),
        Patch(facecolor=ZONE_COLORS["special"], label="Зона special"),
        Patch(facecolor="#4d4d4d", label="Контуры зданий"),
        Line2D([0], [0], color="#777a7b", linewidth=1.2, label="Дороги из исходного слоя"),
        Patch(facecolor="#55a5d5", label="Водные полигоны"),
        Line2D([0], [0], color="#1879b4", linewidth=1.4, label="Линейные водные объекты"),
    ]
    axis.legend(
        handles=legend_handles,
        loc="lower left",
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=7.5,
    )
    fig.tight_layout()
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = {
        "territory": territory_name,
        "map_file": map_path.name,
        "boundary_crs": boundary_crs.to_string(),
        "boundary_area_km2": float(boundary.geometry.area.iloc[0] / 1_000_000),
        "layers": {
            "boundary": boundary_quality,
            "forest_fund": forest_quality,
            "functional_zones": zones_quality,
            "water": {
                **water_quality,
                "polygon_features": int(len(water_bodies)),
                "linear_features": int(len(waterways)),
                "point_features_omitted_from_map": int(water.geom_type.eq("Point").sum()),
            },
            "buildings": buildings_quality,
            "roads": roads_quality,
        },
        "interpretation_limits": [
            "Слой лесного фонда не подтверждает фактический лесной покров или общественный доступ.",
            "Функциональная зона recreation не подтверждает существование входа или право прохода.",
            "Часть исходных геометрий исправляется только в памяти для визуализации; raw не изменяется.",
            "Выходящие за границу объекты отображаются только в пределах границы после обрезки.",
            "Карта не является расчётом стока, подтопления, экологического приоритета или проектных мер.",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка базовой карты Советского поселения.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--territory-name", default="Советское городское поселение")
    args = parser.parse_args()
    report = create_baseline_map(args.data_dir, args.output_dir, args.territory_name)
    print(f"Базовая карта: {args.output_dir.resolve() / report['map_file']}")
    print(f"Карточка карты: {args.output_dir.resolve() / 'baseline_map.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
