from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import pandas as pd
import rasterio


PROJECT_DIR = Path(__file__).resolve().parents[2]
VECTOR_SUFFIXES = {".geojson", ".gpkg", ".shp", ".gml", ".kml"}
RASTER_SUFFIXES = {".tif", ".tiff", ".vrt"}
SUPPORTED_SUFFIXES = VECTOR_SUFFIXES | RASTER_SUFFIXES | {
    ".csv",
    ".graphml",
    ".qgs",
    ".qgz",
}
ROLE_BY_STEM = {
    "boundary": "study_boundary",
    "forest_fund": "green_areas",
    "functional_zones": "planning_zones",
    "water": "water_features",
    "buildings_prepared": "buildings_population",
    "sovetsky_walk": "pedestrian_network",
    "roads": "roads_and_trails",
}
PROFILE_REQUIREMENTS = {
    "baseline": {
        "study_boundary",
        "green_areas",
        "planning_zones",
        "water_features",
        "buildings_population",
        "pedestrian_network",
    },
    "green-access": {
        "study_boundary",
        "public_green_access",
        "buildings_population",
        "pedestrian_network",
    },
    "stormwater": {
        "study_boundary",
        "elevation_model",
        "land_cover",
        "watercourses",
        "catchments",
        "soils",
    },
}
FUTURE_DATA_GAPS = (
    "Цифровая модель рельефа и производные уклонов/водосборов.",
    "Покрытия поверхности и проверенная доля водонепроницаемых площадей.",
    "Почвы, грунты, уровень грунтовых вод и ограничения инфильтрации.",
    "Подтверждённые зоны подтопления, гидрология и пропускная способность водоотвода.",
    "Тепловые наблюдения и/или спутниковый слой температуры поверхности.",
    "Население и социальная уязвимость с документированными датой и методикой.",
    "Подтверждённые общественные зелёные пространства, входы и режим доступа.",
    "Инженерные сети, собственность/землепользование и охранные ограничения.",
    "Полевые сведения о биоразнообразии и состоянии экосистем.",
    "Локальные цены, капитальные и эксплуатационные затраты природоориентированных мер.",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_fingerprint(path: Path) -> tuple[int, str, list[Path]]:
    sidecar_suffixes = {".dbf", ".shx", ".prj", ".cpg", ".qix"}
    components = [path]
    if path.suffix.lower() == ".shp":
        components.extend(
            sibling
            for sibling in path.parent.glob(path.stem + ".*")
            if sibling.suffix.lower() in sidecar_suffixes
        )
    components = sorted(set(components))
    if len(components) == 1:
        return path.stat().st_size, _sha256(path), []
    digest = hashlib.sha256()
    total_bytes = 0
    for component in components:
        component_hash = _sha256(component)
        total_bytes += component.stat().st_size
        digest.update(component.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(component_hash.encode("ascii"))
        digest.update(b"\n")
    return total_bytes, digest.hexdigest(), components[1:]


def _issue(
    issues: list[dict[str, str]],
    severity: str,
    code: str,
    file: str,
    message: str,
) -> None:
    issues.append(
        {
            "severity": severity,
            "code": code,
            "file": file,
            "message": message,
        }
    )


def _vector_layer_names(path: Path) -> list[str | None]:
    if path.suffix.lower() != ".gpkg":
        return [None]
    try:
        layers = gpd.list_layers(path)
    except Exception:
        return [None]
    return [str(name) for name in layers["name"].tolist()] or [None]


def _audit_vector(
    path: Path,
    relative_path: str,
    issues: list[dict[str, str]],
    boundary: gpd.GeoDataFrame | None,
    layer_name: str | None = None,
) -> dict[str, Any]:
    layer = gpd.read_file(path, layer=layer_name)
    geometries = layer.geometry
    nonempty_mask = [
        geometry is not None and not pd.isna(geometry) and not geometry.is_empty
        for geometry in geometries
    ]
    nonempty = geometries.loc[nonempty_mask]
    invalid_count = sum(1 for geometry in nonempty if not geometry.is_valid)
    empty_count = len(geometries) - len(nonempty)
    normalized_wkb = [
        geometry.normalize().wkb for geometry in nonempty
    ]
    duplicate_count = len(normalized_wkb) - len(set(normalized_wkb))
    crs = layer.crs.to_string() if layer.crs is not None else None
    bounds = None
    if not nonempty.empty:
        bounds = [float(value) for value in layer.total_bounds]

    intersects_count: int | None = None
    outside_count: int | None = None
    if boundary is not None and layer.crs is not None:
        projected = layer.to_crs(boundary.crs)
        usable_mask = [
            geometry is not None and not pd.isna(geometry) and not geometry.is_empty
            for geometry in projected.geometry
        ]
        usable = projected.geometry.loc[usable_mask]
        boundary_shape = boundary.geometry.union_all()
        intersects_count = int(usable.intersects(boundary_shape).sum())
        outside_count = int(len(usable) - intersects_count)

    fields = [str(column) for column in layer.columns if column != layer.geometry.name]
    if layer.crs is None:
        _issue(issues, "high", "missing_crs", relative_path, "У слоя не указана система координат.")
    if layer.empty:
        _issue(issues, "high", "empty_layer", relative_path, "Слой не содержит объектов.")
    if empty_count:
        _issue(
            issues,
            "medium",
            "empty_geometries",
            relative_path,
            f"Пустые или отсутствующие геометрии: {empty_count}.",
        )
    if invalid_count:
        _issue(
            issues,
            "medium",
            "invalid_geometries",
            relative_path,
            f"Невалидные геометрии: {invalid_count}; исходник не исправлялся.",
        )
    if duplicate_count:
        _issue(
            issues,
            "low",
            "duplicate_geometries",
            relative_path,
            f"Повторяющиеся геометрии: {duplicate_count}.",
        )
    if outside_count:
        _issue(
            issues,
            "low",
            "features_outside_boundary",
            relative_path,
            f"Объекты, не пересекающие границу анализа: {outside_count}.",
        )

    return {
        "format": path.suffix.lower().lstrip(".").upper(),
        "layer": layer_name,
        "records": int(len(layer)),
        "crs": crs,
        "geometry_types": {
            str(kind): int(count) for kind, count in layer.geom_type.value_counts().items()
        },
        "fields": fields,
        "empty_geometries": empty_count,
        "invalid_geometries": invalid_count,
        "duplicate_geometries": duplicate_count,
        "bounds_in_source_crs": bounds,
        "features_intersecting_boundary": intersects_count,
        "features_not_intersecting_boundary": outside_count,
    }


def _audit_raster(
    path: Path,
    relative_path: str,
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    with rasterio.open(path) as dataset:
        crs = dataset.crs.to_string() if dataset.crs else None
        if crs is None:
            _issue(issues, "medium", "raster_crs_missing", relative_path, "У растра не задана CRS.")
        return {
            "format": "Raster",
            "records": None,
            "crs": crs,
            "width": dataset.width,
            "height": dataset.height,
            "band_count": dataset.count,
            "bounds": [float(value) for value in dataset.bounds],
            "resolution": [float(dataset.res[0]), float(dataset.res[1])],
            "dtypes": list(dataset.dtypes),
            "nodata": dataset.nodata,
            "band_descriptions": list(dataset.descriptions),
        }


def _audit_qgis_project(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".qgz":
        with zipfile.ZipFile(path) as archive:
            qgs_files = [name for name in archive.namelist() if name.lower().endswith(".qgs")]
            if not qgs_files:
                raise ValueError("В архиве QGZ не найден файл проекта QGS.")
            content = archive.read(qgs_files[0])
    else:
        content = path.read_bytes()
    root = ET.fromstring(content)
    layers = []
    for map_layer in root.findall(".//projectlayers/maplayer"):
        layers.append(
            {
                "name": map_layer.findtext("layername"),
                "source": map_layer.findtext("datasource"),
                "provider": map_layer.findtext("provider"),
            }
        )
    return {
        "format": "QGIS project reference",
        "records": len(layers),
        "crs": None,
        "layers": layers,
        "note": "Проект QGIS содержит ссылки и оформление; сами источники данных проверяются отдельно.",
    }


def _load_registry(path: Path | None, issues: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "asset" not in (reader.fieldnames or []):
            _issue(
                issues,
                "medium",
                "registry_missing_asset_column",
                str(path),
                "В реестре метаданных отсутствует обязательная колонка asset.",
            )
            return {}
        registry: dict[str, dict[str, str]] = {}
        for row in reader:
            asset = (row.get("asset") or "").strip().replace("\\", "/")
            if asset:
                registry[asset] = {
                    key: (value or "").strip() for key, value in row.items() if key
                }
    return registry


def _asset_roles(item: dict[str, Any]) -> set[str]:
    metadata_roles = str(item.get("metadata", {}).get("role", "")).strip()
    roles = {role.strip() for role in metadata_roles.split(";") if role.strip()}
    stem = Path(str(item["file"]).split("#", 1)[0]).stem.lower()
    inferred_role = ROLE_BY_STEM.get(stem)
    if inferred_role:
        roles.add(inferred_role)
    if stem in {"waterways", "watercourses"}:
        roles.add("watercourses")
    return roles


def _readiness(
    profile: str,
    inventory: list[dict[str, Any]],
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    required_roles = PROFILE_REQUIREMENTS[profile]
    usable_assets = [item for item in inventory if item["inspection_status"] == "read"]
    available_roles = (
        set().union(*(_asset_roles(item) for item in usable_assets)) if usable_assets else set()
    )
    missing_roles = sorted(required_roles - available_roles)
    readiness = {
        "profile": profile,
        "required_roles": sorted(required_roles),
        "available_roles": sorted(available_roles),
        "missing_roles": missing_roles,
        "ready": not missing_roles,
    }
    if missing_roles:
        _issue(
            issues,
            "medium",
            "analysis_profile_incomplete",
            profile,
            "Для выбранного анализа не найдены роли: " + ", ".join(missing_roles),
        )
    return readiness


def _audit_csv(
    path: Path, relative_path: str, issues: list[dict[str, str]]
) -> dict[str, Any]:
    table = pd.read_csv(path)
    null_counts = {str(column): int(count) for column, count in table.isna().sum().items()}
    fields = [str(column) for column in table.columns]
    if table.empty:
        _issue(issues, "medium", "empty_table", relative_path, "Таблица не содержит строк.")
    columns_with_nulls = {name: count for name, count in null_counts.items() if count}
    if columns_with_nulls:
        _issue(
            issues,
            "low",
            "null_values",
            relative_path,
            f"Пропуски по столбцам: {columns_with_nulls}.",
        )
    return {
        "format": "CSV",
        "records": int(len(table)),
        "crs": None,
        "geometry_types": {},
        "fields": fields,
        "null_values_by_field": null_counts,
    }


def _audit_graphml(
    path: Path, relative_path: str, issues: list[dict[str, str]]
) -> dict[str, Any]:
    graph = nx.read_graphml(path)
    graph_crs = graph.graph.get("crs")
    edge_attributes = {
        str(key)
        for _, _, attributes in graph.edges(data=True)
        for key in attributes
    }
    node_attributes = {
        str(key) for _, attributes in graph.nodes(data=True) for key in attributes
    }
    components = (
        nx.number_connected_components(graph.to_undirected()) if graph.number_of_nodes() else 0
    )
    missing_coordinates = sum(
        1 for _, attrs in graph.nodes(data=True) if "x" not in attrs or "y" not in attrs
    )
    if graph_crs is None:
        _issue(issues, "medium", "graph_crs_missing", relative_path, "В GraphML не задана CRS.")
    if missing_coordinates:
        _issue(
            issues,
            "medium",
            "graph_coordinates_missing",
            relative_path,
            f"Узлы без координат x/y: {missing_coordinates}.",
        )
    if "time_min" not in edge_attributes:
        _issue(
            issues,
            "medium",
            "graph_travel_time_missing",
            relative_path,
            "Не найден атрибут времени пути time_min на рёбрах.",
        )
    if components > 1:
        _issue(
            issues,
            "low",
            "graph_disconnected",
            relative_path,
            f"Связных компонент: {components}.",
        )
    return {
        "format": "GraphML",
        "records": int(graph.number_of_nodes()),
        "crs": str(graph_crs) if graph_crs is not None else None,
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "connected_components_undirected": int(components),
        "node_fields": sorted(node_attributes),
        "edge_fields": sorted(edge_attributes),
        "nodes_missing_xy": int(missing_coordinates),
    }


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Аудит исходных данных: {report['territory']}",
        "",
        f"Дата формирования: {report['generated_at']}",
        "",
        "## Сводка",
        "",
        f"- Файлов найдено: {report['summary']['files_found']}.",
        f"- Файлов прочитано: {report['summary']['files_read']}.",
        f"- Замечаний качества: {report['summary']['issues_total']}.",
        f"- Критичных ошибок чтения: {report['summary']['high_issues']}.",
        f"- Объектов инвентаризации с реестром метаданных: "
        f"{report['summary']['registered_assets']}/{report['summary']['assets_total']}.",
        "",
        "Проверка описывает структуру и внутреннюю целостность файлов. Она не доказывает актуальность,",
        "юридическую силу, тематическую точность, полноту данных или пригодность для инженерного проекта.",
        "Файлы в `raw` не изменяются.",
        "",
        "## Найденные замечания",
        "",
    ]
    if report["issues"]:
        lines.extend(
            f"- **{issue['severity'].upper()} — {issue['code']}** (`{issue['file']}`): "
            f"{issue['message']}"
            for issue in report["issues"]
        )
    else:
        lines.append("Замечаний автоматических проверок нет.")
    if report.get("readiness"):
        readiness = report["readiness"]
        lines.extend(
            [
                "",
                f"## Готовность профиля `{readiness['profile']}`",
                "",
                f"- Статус: {'готов' if readiness['ready'] else 'не готов'}.",
                f"- Доступные роли: {', '.join(readiness['available_roles']) or 'нет'}.",
                f"- Не хватает: {', '.join(readiness['missing_roles']) or 'нет'}.",
            ]
        )
    lines.extend(["", "## Инвентаризация", "", "Подробная таблица сохранена в `data_inventory.csv`."])
    lines.extend(["", "## Пробелы для следующих модулей", ""])
    lines.extend(f"- {gap}" for gap in report["future_data_gaps"])
    lines.extend(
        [
            "",
            "## Повторный запуск",
            "",
            "```powershell",
            r".\.venv\Scripts\python.exe -m green_blue.data_audit --territory sovetsky",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def audit_dataset(
    data_dir: Path,
    output_dir: Path,
    territory: str,
    profile: str = "audit",
    registry_path: Path | None = None,
) -> dict[str, Any]:
    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir == data_dir or data_dir in output_dir.parents:
        raise ValueError("Каталог результатов аудита должен находиться вне каталога исходников raw.")
    if profile != "audit" and profile not in PROFILE_REQUIREMENTS:
        raise ValueError(f"Неизвестный профиль аудита: {profile}")
    issues: list[dict[str, str]] = []
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Не найден каталог исходных данных: {data_dir}")
    files = sorted(path for path in data_dir.rglob("*") if path.is_file())
    if not files:
        _issue(issues, "high", "no_input_files", str(data_dir), "В каталоге raw не найдены файлы.")

    registry_file = registry_path or data_dir.parent / "data_register.csv"
    registry = _load_registry(registry_file, issues)
    boundary: gpd.GeoDataFrame | None = None
    boundary_assets = [
        (path, layer_name)
        for path in files
        if path.suffix.lower() in VECTOR_SUFFIXES
        for layer_name in _vector_layer_names(path)
        if (
            Path(path.relative_to(data_dir).as_posix()).stem.lower() == "boundary"
            or registry.get(
                path.relative_to(data_dir).as_posix()
                + (f"#{layer_name}" if layer_name else ""),
                registry.get(path.relative_to(data_dir).as_posix(), {}),
            ).get("role")
            == "study_boundary"
        )
    ]
    for boundary_path, boundary_layer in boundary_assets:
        try:
            candidate_boundary = gpd.read_file(boundary_path, layer=boundary_layer)
            usable_boundary = (
                not candidate_boundary.empty
                and candidate_boundary.crs is not None
                and all(
                    geometry is not None
                    and not pd.isna(geometry)
                    and not geometry.is_empty
                    and geometry.is_valid
                    for geometry in candidate_boundary.geometry
                )
            )
        except Exception as error:
            _issue(
                issues,
                "high",
                "boundary_read_error",
                boundary_path.relative_to(data_dir).as_posix(),
                f"{type(error).__name__}: {error}",
            )
            continue
        if usable_boundary:
            boundary = candidate_boundary
            break
        _issue(
            issues,
            "high",
            "boundary_unusable",
            boundary_path.relative_to(data_dir).as_posix(),
            "Граница пуста, без CRS или содержит отсутствующую/пустую/невалидную геометрию; "
            "проверка пространственного покрытия отключена.",
        )

    inventory: list[dict[str, Any]] = []
    primary_files = [
        path
        for path in files
        if not (
            path.suffix.lower() in {".dbf", ".shx", ".prj", ".cpg", ".qix"}
            and path.with_suffix(".shp").is_file()
        )
    ]
    for path in primary_files:
        relative_path = path.relative_to(data_dir).as_posix()
        layer_names: list[str | None] = (
            _vector_layer_names(path) if path.suffix.lower() in VECTOR_SUFFIXES else [None]
        )
        with path.open("rb") as source:
            is_lfs_pointer = source.read(120).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            )
        for layer_name in layer_names:
            asset = relative_path + (f"#{layer_name}" if layer_name else "")
            metadata = registry.get(asset, registry.get(relative_path, {}))
            asset_bytes, asset_sha256, sidecars = _asset_fingerprint(path)
            item: dict[str, Any] = {
                "file": relative_path,
                "asset": asset,
                "bytes": asset_bytes,
                "sha256": asset_sha256,
                "format": path.suffix.lower().lstrip("."),
                "records": None,
                "crs": None,
                "geometry_types": {},
                "fields": [],
                "inspection_error": None,
                "inspection_status": "pending",
                "metadata": metadata,
                "metadata_status": "registered" if metadata else "not_registered",
                "metadata_unknown_fields": [
                    field
                    for field in (
                        "provider",
                        "owner",
                        "acquired_at",
                        "data_as_of",
                        "method",
                        "license",
                        "permitted_use",
                    )
                    if not metadata.get(field)
                    or metadata[field].strip().lower()
                    in {"unknown", "не установлено", "неизвестно", "n/a"}
                ],
                "inferred_roles": sorted(_asset_roles({"file": asset, "metadata": metadata})),
                "auxiliary_files": [sidecar.name for sidecar in sidecars],
                "inspection_scope": None,
            }
            if is_lfs_pointer:
                message = "Вместо данных найден указатель Git LFS."
                item["inspection_error"] = message
                item["inspection_status"] = "error"
                _issue(issues, "high", "git_lfs_pointer", asset, message)
            elif path.suffix.lower() not in SUPPORTED_SUFFIXES:
                item["inspection_status"] = "unsupported"
                _issue(
                    issues,
                    "low",
                    "unsupported_format",
                    asset,
                    "Формат сохранён в каталоге, но автоматический разбор не реализован.",
                )
            else:
                try:
                    suffix = path.suffix.lower()
                    if suffix in VECTOR_SUFFIXES:
                        item.update(
                            _audit_vector(path, asset, issues, boundary, layer_name)
                        )
                    elif suffix in RASTER_SUFFIXES:
                        item.update(_audit_raster(path, asset, issues))
                    elif suffix == ".csv":
                        item.update(_audit_csv(path, asset, issues))
                    elif suffix == ".graphml":
                        item.update(_audit_graphml(path, asset, issues))
                    else:
                        item.update(_audit_qgis_project(path))
                        item["metadata_status"] = "reference_only"
                        item["inspection_status"] = "reference_only"
                        item["inspection_scope"] = (
                            "Проект проверен как набор ссылок; источники слоёв проверяются отдельно."
                        )
                    if item["inspection_status"] == "pending":
                        item["inspection_status"] = "read"
                except Exception as error:
                    message = f"{type(error).__name__}: {error}"
                    item["inspection_error"] = message
                    item["inspection_status"] = "error"
                    _issue(issues, "high", "read_error", asset, message)
            inventory.append(item)

    readiness = (
        _readiness(profile, inventory, issues) if profile != "audit" else None
    )
    registered_assets = sum(
        item["metadata_status"] == "registered" for item in inventory
    )
    assets_with_unknown_metadata = sum(
        bool(item["metadata_unknown_fields"]) for item in inventory
    )
    if registry and registered_assets < len(inventory):
        _issue(
            issues,
            "low",
            "assets_without_metadata",
            str(registry_file),
            f"Нет записи метаданных для объектов: {len(inventory) - registered_assets}. "
            "Добавьте строки в реестр или укажите «не установлено».",
        )
    if assets_with_unknown_metadata:
        _issue(
            issues,
            "low",
            "source_metadata_unknown",
            str(registry_file),
            f"У объектов не установлены отдельные сведения о происхождении, дате, методике "
            f"или условиях использования: {assets_with_unknown_metadata}.",
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "data_inventory.csv"
    csv_fields = (
        "file",
        "asset",
        "format",
        "bytes",
        "sha256",
        "records",
        "crs",
        "geometry_types",
        "fields",
        "layer",
        "metadata_status",
        "metadata",
        "inferred_roles",
        "auxiliary_files",
        "metadata_unknown_fields",
        "inspection_status",
        "width",
        "height",
        "band_count",
        "resolution",
        "nodata",
        "inspection_scope",
        "inspection_error",
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for item in inventory:
            row = item.copy()
            row["geometry_types"] = json.dumps(row["geometry_types"], ensure_ascii=False)
            row["fields"] = json.dumps(row["fields"], ensure_ascii=False)
            row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
            row["inferred_roles"] = json.dumps(row["inferred_roles"], ensure_ascii=False)
            row["auxiliary_files"] = json.dumps(row["auxiliary_files"], ensure_ascii=False)
            writer.writerow(row)

    report = {
        "territory": territory,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "inventory_file": csv_path.name,
        "summary": {
            "files_found": len(files),
            "files_read": len(
                {
                    item["file"]
                    for item in inventory
                    if item["inspection_status"] in {"read", "reference_only"}
                }
            ),
            "assets_total": len(inventory),
            "assets_read": sum(
                item["inspection_status"] in {"read", "reference_only"}
                for item in inventory
            ),
            "registered_assets": registered_assets,
            "assets_with_unknown_metadata": assets_with_unknown_metadata,
            "issues_total": len(issues),
            "high_issues": sum(issue["severity"] == "high" for issue in issues),
        },
        "selected_profile": profile,
        "readiness": readiness,
        "registry_file": str(registry_file) if registry_file.is_file() else None,
        "future_data_gaps": list(FUTURE_DATA_GAPS),
        "inventory": inventory,
        "issues": issues,
        "limitations": [
            "Автоматические проверки не подтверждают актуальность и достоверность источников.",
            "Изменение и автоматическое исправление файлов raw не выполняется.",
            "Пересечение геометрии с границей — только пространственный индикатор, не проверка полноты слоя.",
        ],
    }
    (output_dir / "data_quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "data_quality_report.md").write_text(
        _markdown_report(report), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Аудит исходных GIS-данных территории.")
    parser.add_argument("--territory", default="sovetsky")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--profile",
        choices=("audit", *PROFILE_REQUIREMENTS),
        default="audit",
        help="audit проверяет предоставленные файлы; остальные профили проверяют готовность анализа.",
    )
    parser.add_argument("--registry", type=Path, help="CSV-реестр происхождения и условий использования.")
    args = parser.parse_args()

    data_dir = args.data_dir or PROJECT_DIR / "data" / args.territory / "raw"
    default_output_dir = (
        PROJECT_DIR / "data" / args.territory / "processed" / "data_audit"
    )
    if args.profile != "audit":
        default_output_dir = default_output_dir / args.profile
    output_dir = args.output_dir or default_output_dir
    report = audit_dataset(
        data_dir,
        output_dir,
        args.territory,
        profile=args.profile,
        registry_path=args.registry,
    )
    print(
        f"Аудит {args.territory}: файлов {report['summary']['files_found']}, "
        f"замечаний {report['summary']['issues_total']}, "
        f"ошибок высокого уровня {report['summary']['high_issues']}."
    )
    if report["readiness"]:
        print(
            f"Профиль {args.profile}: "
            f"{'готов' if report['readiness']['ready'] else 'не готов'}."
        )
    print(f"Отчёт: {output_dir}")
    return 1 if report["summary"]["high_issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
