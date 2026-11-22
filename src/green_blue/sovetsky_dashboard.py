from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import geopandas as gpd

from green_blue.sovetsky import (
    DEFAULT_CONFIG_FILE,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SNAP_WALKING_SPEED_M_PER_MIN,
    DEFAULT_THRESHOLDS_MIN,
    PROJECT_DIR,
    run_analysis,
)


MAP_FILENAME = "interactive_map.html"
PROPERTY_FIELDS = {
    "accessibility": (
        "building_id",
        "population",
        "snap_distance_m",
        "recreation_time_min",
        "forest_fund_reference_time_min",
    ),
    "recreation": ("fid", "name", "full_name", "functional_zone"),
    "forest": ("service_id", "service_name", "capacity"),
    "water": (
        "index",
        "name",
        "name:ru",
        "name:en",
        "natural",
        "water",
        "waterway",
        "source",
        "type",
    ),
    "waterways": (
        "index",
        "name",
        "name:ru",
        "name:en",
        "waterway",
        "source",
        "type",
    ),
}

HTML_TEMPLATE = r"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ВЗГК Советского — интерактивная карта</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
  <style>
    :root { color-scheme: light; font-family: "Segoe UI", Arial, sans-serif; color: #23332f; }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    #map { position: absolute; inset: 0 0 0 360px; background: #e8eee8; }
    .panel {
      position: absolute; inset: 0 auto 0 0; z-index: 1000; width: 360px;
      overflow-y: auto; padding: 22px 20px; background: #fff;
      box-shadow: 2px 0 14px #18342a24;
    }
    h1 { margin: 0 0 8px; font-size: 21px; line-height: 1.25; }
    .subtitle { margin: 0 0 20px; color: #5b6d65; font-size: 13px; line-height: 1.45; }
    label { display: block; margin: 16px 0 7px; font-size: 13px; font-weight: 650; }
    select, input[type=range] { width: 100%; }
    select { padding: 9px; border: 1px solid #ccd7d0; border-radius: 6px; background: white; }
    .range-label { display: flex; justify-content: space-between; align-items: baseline; }
    #threshold-value { color: #176844; font-size: 20px; font-weight: 700; }
    input[type=range] { accent-color: #218255; }
    .hint { margin: 6px 0 14px; color: #64746d; font-size: 12px; line-height: 1.45; }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin: 18px 0; }
    .metric { padding: 12px; border-radius: 8px; background: #f0f5f1; }
    .metric strong { display: block; color: #176844; font-size: 20px; }
    .metric span { display: block; margin-top: 4px; color: #5b6d65; font-size: 11px; line-height: 1.35; }
    .legend { margin: 13px 0 18px; font-size: 12px; line-height: 1.8; }
    .swatch { display: inline-block; width: 11px; height: 11px; margin-right: 7px; border-radius: 50%; }
    .note { margin-top: 15px; padding: 11px; border-left: 3px solid #d5a333; background: #fff9e9; color: #5d5135; font-size: 11px; line-height: 1.5; }
    .leaflet-control-layers { border-radius: 7px !important; }
    .popup-title { margin-bottom: 6px; font-weight: 700; }
    .popup-row { margin: 3px 0; }
    @media (max-width: 700px) {
      #map { inset: 0; }
      .panel { inset: 10px auto 10px 10px; width: min(330px, calc(100vw - 20px)); max-height: 52vh; border-radius: 10px; }
      h1 { font-size: 18px; }
      .subtitle { margin-bottom: 10px; }
      .metrics { margin: 10px 0; }
      .leaflet-control-layers { margin-top: max(55vh, 300px) !important; }
    }
  </style>
</head>
<body>
  <aside class="panel">
    <h1>Водно-зелёный каркас</h1>
    <p class="subtitle">Советское городское поселение<br>Интерактивная схема и сценарная оценка пешей доступности</p>

    <label for="target">Цель маршрута</label>
    <select id="target">
      <option value="recreation_time_min">Функциональные зоны recreation</option>
      <option value="forest_fund_reference_time_min">Лесной фонд (справочный слой)</option>
    </select>

    <div class="range-label">
      <label for="threshold">Порог времени пешком</label>
      <span id="threshold-value">10 мин</span>
    </div>
    <input id="threshold" type="range" min="1" max="30" step="1" value="10">
    <p class="hint">Порог применяется к рассчитанному сетевому времени пути. Исходные сценарии модели: 5, 10 и 15 минут; ползунок также позволяет сравнить промежуточные значения.</p>

    <div class="metrics" aria-live="polite">
      <div class="metric"><strong id="population">—</strong><span>оценка жителей в пределах порога</span></div>
      <div class="metric"><strong id="share">—</strong><span>доля от общей модельной оценки населения</span></div>
      <div class="metric"><strong id="buildings">—</strong><span>зданий в пределах порога</span></div>
      <div class="metric"><strong id="population-total">—</strong><span>общая модельная оценка населения</span></div>
    </div>

    <div class="legend">
      <div><i class="swatch" style="background:#218255"></i>В пределах порога</div>
      <div><i class="swatch" style="background:#c64e4e"></i>За пределами порога</div>
      <div><i class="swatch" style="background:#929b9b"></i>Время маршрута не рассчитано</div>
    </div>
    <p class="hint">Щёлкните по точке здания или полигону слоя, чтобы увидеть его атрибуты. Переключение тематических слоёв — в правом верхнем углу карты.</p>
    <div class="note"><strong>Ограничения интерпретации.</strong> Доступность рассчитана по сохранённому пешеходному графу и прямой привязке здания к ближайшему узлу со скоростью 80 м/мин. Зоны recreation не подтверждают публичный вход или право прохода; лесной фонд не подтверждает фактическую зелень или доступ. Пороги — сценарные, не нормативные. Подложка OpenStreetMap и тайлы требуют подключения к интернету.</div>
  </aside>
  <div id="map" role="application" aria-label="Интерактивная карта водно-зелёного каркаса"></div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
  <script>
    "use strict";
    const encoded = "__DATA_BASE64__";
    const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
    const data = JSON.parse(new TextDecoder().decode(bytes));
    const map = L.map("map", {preferCanvas: true});
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);

    const colors = {served: "#218255", notServed: "#c64e4e", unknown: "#929b9b"};
    const overlays = {};

    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      })[character]);
    }
    function formatNumber(value, digits = 0) {
      return Number(value).toLocaleString("ru-RU", {
        maximumFractionDigits: digits,
        minimumFractionDigits: digits
      });
    }
    function displayValue(value) {
      if (value === null || value === undefined || value === "") return null;
      if (typeof value === "boolean") return value ? "да" : "нет";
      if (typeof value === "number") return formatNumber(value, 2);
      return String(value);
    }
    function popup(title, properties, fields) {
      const rows = fields
        .map(([label, key]) => {
          const value = displayValue(properties[key]);
          return value === null ? "" :
            `<div class="popup-row"><b>${escapeHtml(label)}:</b> ${escapeHtml(value)}</div>`;
        })
        .filter(Boolean)
        .join("");
      return `<div class="popup-title">${escapeHtml(title)}</div>${rows}`;
    }
    function addPolygonLayer(key, title, style, fields, labelField) {
      const layer = L.geoJSON(data[key], {
        style,
        onEachFeature(feature, item) {
          item.bindPopup(() => popup(title, feature.properties || {}, fields));
          const label = feature.properties && feature.properties[labelField];
          if (label) item.bindTooltip(escapeHtml(label));
        }
      });
      overlays[title] = layer;
      return layer;
    }

    const boundary = addPolygonLayer("boundary", "Граница анализа", {
      color: "#283a34", weight: 2, fill: false
    }, [["Название", "name"]], "name").addTo(map);
    const forest = addPolygonLayer("forest", "Лесной фонд", {
      color: "#315f3b", weight: 0.6, fillColor: "#477a43", fillOpacity: 0.28
    }, [["Название в источнике", "service_name"], ["Идентификатор", "service_id"], ["Пропускная способность", "capacity"]], "service_name").addTo(map);
    const recreation = addPolygonLayer("recreation", "Функциональная зона", {
      color: "#638d48", weight: 0.65, fillColor: "#a8cf8a", fillOpacity: 0.34
    }, [["Функциональная категория", "functional_zone"], ["Обозначение", "name"], ["Полное название", "full_name"], ["ID", "fid"]], "name").addTo(map);
    const water = addPolygonLayer("water", "Водный объект (полигон)", {
      color: "#2878a8", weight: 0.7, fillColor: "#55a5d5", fillOpacity: 0.58
    }, [["Название", "name:ru"], ["Название (англ.)", "name:en"], ["Тип природного объекта", "natural"], ["Вид воды", "water"], ["Источник", "source"], ["Индекс", "index"]], "name:ru").addTo(map);
    const waterways = L.geoJSON(data.waterways, {
      style: {color: "#126da6", weight: 2, opacity: 0.9},
      onEachFeature(feature, item) {
        item.bindPopup(() => popup("Линейный водный объект", feature.properties || {}, [
          ["Название", "name:ru"], ["Название (англ.)", "name:en"],
          ["Тип водотока", "waterway"], ["Источник", "source"], ["Индекс", "index"]
        ]));
      }
    }).addTo(map);
    overlays["Линейные водные объекты"] = waterways;

    let activeTarget = "recreation_time_min";
    let activeThreshold = 10;
    const accessLayer = L.geoJSON(data.accessibility, {
      pointToLayer(feature, latlng) {
        return L.circleMarker(latlng, {
          radius: 4, color: "#fff", weight: 0.7, fillOpacity: 0.88
        });
      },
      onEachFeature(feature, item) {
        item.bindPopup(() => {
          const props = feature.properties || {};
          const time = props[activeTarget];
          const targetName = activeTarget === "recreation_time_min"
            ? "время до зоны recreation, мин" : "время до лесного фонда, мин";
          return popup("Здание и оценка доступности", {
            ...props,
            selected_time: time,
            selected_target: targetName
          }, [
            ["ID здания", "building_id"], ["Оценка населения", "population"],
            ["Выбранная цель", "selected_target"], ["Время пешком, мин", "selected_time"],
            ["Привязка к графу, м", "snap_distance_m"]
          ]);
        });
      }
    }).addTo(map);
    overlays["Здания и пешеходная доступность"] = accessLayer;
    L.control.layers(null, overlays, {collapsed: false, position: "topright"}).addTo(map);
    map.fitBounds(boundary.getBounds(), {padding: [20, 20]});

    function updateScenario() {
      const targetSelect = document.getElementById("target");
      const thresholdInput = document.getElementById("threshold");
      activeTarget = targetSelect.value;
      activeThreshold = Number(thresholdInput.value);
      document.getElementById("threshold-value").textContent = `${activeThreshold} мин`;

      let populationReached = 0;
      let buildingsReached = 0;
      accessLayer.eachLayer(item => {
        const properties = item.feature.properties || {};
        const time = properties[activeTarget];
        const reachable = time !== null && time !== undefined && Number(time) <= activeThreshold;
        if (time === null || time === undefined) {
          item.setStyle({fillColor: colors.unknown, color: "#fff"});
        } else if (reachable) {
          item.setStyle({fillColor: colors.served, color: "#fff"});
          populationReached += Number(properties.population) || 0;
          buildingsReached += 1;
        } else {
          item.setStyle({fillColor: colors.notServed, color: "#fff"});
        }
      });
      const total = data.summary.study_area.building_population_estimate_in_boundary;
      document.getElementById("population").textContent = formatNumber(populationReached);
      document.getElementById("share").textContent =
        `${formatNumber(total ? populationReached / total * 100 : 0, 1)}%`;
      document.getElementById("buildings").textContent = formatNumber(buildingsReached);
      document.getElementById("population-total").textContent = formatNumber(total);
    }
    document.getElementById("target").addEventListener("change", updateScenario);
    document.getElementById("threshold").addEventListener("input", updateScenario);
    updateScenario();
  </script>
</body>
</html>
"""


def _read_collection(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден слой для интерактивной карты: {path}")
    collection = json.loads(path.read_text(encoding="utf-8-sig"))
    if collection.get("type") != "FeatureCollection":
        raise ValueError(f"Ожидался GeoJSON FeatureCollection: {path}")
    return collection


def _compact_collection(
    collection: dict[str, Any],
    properties: tuple[str, ...],
) -> dict[str, Any]:
    features = []
    for feature in collection["features"]:
        geometry = feature.get("geometry")
        if not geometry:
            continue
        source_properties = feature.get("properties") or {}
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    key: source_properties[key]
                    for key in properties
                    if key in source_properties
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _boundary_collection(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден слой границы территории: {path}")
    boundary = gpd.read_file(path)
    if boundary.empty or boundary.crs is None:
        raise ValueError(f"Граница пустая или не имеет CRS: {path}")
    projected = boundary.to_crs("EPSG:4326")
    return json.loads(projected.to_json(drop_id=True, to_wgs84=True))


def create_interactive_map(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    data = {
        "boundary": _boundary_collection(data_dir / "boundary.geojson"),
        "accessibility": _compact_collection(
            _read_collection(output_dir / "residential_access.geojson"),
            PROPERTY_FIELDS["accessibility"],
        ),
        "recreation": _compact_collection(
            _read_collection(output_dir / "recreation_zones_clipped.geojson"),
            PROPERTY_FIELDS["recreation"],
        ),
        "forest": _compact_collection(
            _read_collection(output_dir / "forest_fund_clipped.geojson"),
            PROPERTY_FIELDS["forest"],
        ),
        "water": _compact_collection(
            _read_collection(output_dir / "water_bodies.geojson"),
            PROPERTY_FIELDS["water"],
        ),
        "waterways": _compact_collection(
            _read_collection(output_dir / "waterways.geojson"),
            PROPERTY_FIELDS["waterways"],
        ),
        "summary": {
            "study_area": {
                "building_population_estimate_in_boundary": summary["study_area"][
                    "building_population_estimate_in_boundary"
                ],
                "area_km2": summary["study_area"]["area_km2"],
            },
            "population_unlocated": summary["data_quality"][
                "population_without_usable_geometry"
            ],
            "walking_network": {
                "nodes": summary["walking_network"]["nodes"],
                "edges": summary["walking_network"]["edges"],
                "source_crs": summary["walking_network"]["source_crs"],
                "target_crs": summary["walking_network"]["target_crs"],
            },
            "snap_speed_m_per_min": summary["parameters"][
                "building_to_network_snap_speed_m_per_min"
            ],
        },
    }
    encoded_data = base64.b64encode(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    html = HTML_TEMPLATE.replace("__DATA_BASE64__", encoded_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    map_path = output_dir / MAP_FILENAME
    map_path.write_text(html, encoding="utf-8")
    return map_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build an interactive green-blue map for Sovetsky."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_FILE)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--thresholds-min", type=float, nargs="+")
    parser.add_argument("--snap-speed-m-per-min", type=float)
    args = parser.parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"Не найдена конфигурация территории: {args.config}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Конфигурация должна быть JSON-объектом: {args.config}")

    data_dir = args.data_dir or PROJECT_DIR / config.get(
        "data_dir", str(DEFAULT_DATA_DIR.relative_to(PROJECT_DIR))
    )
    output_dir = args.output_dir or PROJECT_DIR / config.get(
        "output_dir", str(DEFAULT_OUTPUT_DIR.relative_to(PROJECT_DIR))
    )
    thresholds = (
        args.thresholds_min
        if args.thresholds_min is not None
        else config.get("thresholds_min", DEFAULT_THRESHOLDS_MIN)
    )
    snap_speed = (
        args.snap_speed_m_per_min
        if args.snap_speed_m_per_min is not None
        else config.get("snap_speed_m_per_min", DEFAULT_SNAP_WALKING_SPEED_M_PER_MIN)
    )

    run_analysis(
        data_dir=data_dir,
        output_dir=output_dir,
        thresholds_min=thresholds,
        snap_speed_m_per_min=snap_speed,
        territory_name=config.get("territory_name", "Советское городское поселение"),
    )
    map_path = create_interactive_map(data_dir, output_dir)
    print(f"Интерактивная карта: {map_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
