# @title **GT and CCE Point Editor**
import base64
import hmac
import html
import io
import json
import re
import tempfile
import threading
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import requests
import shapely
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from shapely.geometry import mapping
from streamlit.runtime import get_instance
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Configuration (logins and the Cloudflare keys are in secrets.toml)
API_URL = "https://api.cloudflare.com/client/v4"
ROADS_URL = "https://overpass-api.de/api/interpreter"
DRIVE_URLS = ["https://drive.google.com/uc?export=download&id={id}",
              "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"]
KINDS = ["GT", "CCE"]
VILLAGE_COLS = ["district_en", "taluk_en", "village_en"]
NEW_POINT_VALUES = {"CropName": "Paddy"}   # filled for added points when the file has that column
RASTER_VALUE = 1                   # raster cells with this value are shown
RASTER_RGB = (0, 255, 0)
OVERVIEW_PIXELS = 2000             # raster size for a whole district
DETAIL_KM = 12                     # width of the full-detail raster around the selected point
DETAIL_PIXELS = 1200
GAP_DEGREES = 0.002                # points in gaps up to about 200 m take the nearest village
OUTLINE_DEGREES = 0.0003           # district outline is simplified by about 30 m for display
LOCK_MINUTES = 30                  # a district is freed after this long without any activity
MAP_HEIGHT = 780
POINT_SIZE = 6
RASTER_OPACITY = 0.4
BYTES_PER_WRITE = 900_000          # D1 accepts up to 2 MB in one value
ROWS_PER_READ = 2000
SQL_TYPES = {"integer": "INTEGER", "boolean": "INTEGER", "real": "REAL", "datetime": "TEXT", "text": "TEXT"}
FIXED_FIELDS = [["Longitude", "real"], ["Latitude", "real"], *([c, "text"] for c in VILLAGE_COLS), ["Last_Edited_By", "text"]]

CSS = """
<style>
[data-testid="stHeader"] {height: 0; min-height: 0; background: transparent;}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display: none;}
[data-testid="stExpandSidebarButton"] {position: fixed; top: 4px; left: 4px; z-index: 1000; background: #ffffff;
    border: 1px solid #ced4da; border-radius: 6px;}
[data-testid="stMainBlockContainer"] {padding: 6px 12px 0 12px; max-width: 100%;}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap: 6px;}
[data-testid="stSidebarResizeHandle"] {display: none;}
[data-testid="stSidebar"][data-collapsed="false"] {width: 210px !important; min-width: 210px !important; max-width: 210px !important;}
[data-testid="stSidebarHeader"] {height: 36px; min-height: 36px; padding: 4px 8px; margin: 0;}
[data-testid="stSidebarContent"] {padding: 0 6px;}
[data-testid="stSidebarUserContent"] {padding: 0 12px 12px 12px;}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {padding: 6px 8px 20px 8px;}
.attributes div {margin-bottom: 6px; font-size: 14px; line-height: 1.3; overflow-wrap: anywhere;}
.info {display: flex; flex-wrap: wrap; gap: 0 18px; align-items: center; padding: 2px 4px; font-size: 14px;}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
body:has([data-testid="stExpandSidebarButton"]) .st-key-top {padding-left: 34px;}
.info .unsaved {color: #c2500a; font-weight: 600;}
.info .hint {color: #0d6efd; font-weight: 600;}
[data-testid="stLayoutWrapper"]:has(> .st-key-bar) {position: sticky; bottom: 0; z-index: 50;}
.st-key-bar {padding: 4px 0 6px 0; background: BAR_COLOR;}
.st-key-bar button {border: none; min-height: 40px;}
.st-key-bar button p {font-weight: 600; white-space: nowrap;}
.st-key-bar button:disabled {opacity: 0.45;}
.st-key-prev button, .st-key-next button {background: #0d6efd !important; color: #ffffff !important;}
.st-key-find button {background: #198754 !important; color: #ffffff !important;}
.st-key-add button {background: #6f42c1 !important; color: #ffffff !important;}
.st-key-delete button {background: #dc3545 !important; color: #ffffff !important;}
.st-key-save button {background: #ffc107 !important; color: #212529 !important;}
</style>
"""

# The map runs in its own frame and stays open, so moving between points does not reload it
MAP_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html, body {margin: 0;}
#map {width: 100%; background: #ffffff;}
#map.adding {cursor: crosshair;}
.leaflet-image-layer {image-rendering: pixelated;}
</style></head>
<body><div id="map"></div>
<script>
const post = (type, data) => window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, data), "*");
const instance = Math.random().toString(36).slice(2);
const events = [], assets = {}, asked = {};
let count = 0, map = null, args = null, dragging = false, focused = null, groups = {}, images = {};

// Every action is kept in a short list, so quick actions are never lost
function emit(event) {
    count += 1;
    events.push(Object.assign(event, {seq: count}));
    post("streamlit:setComponentValue", {value: {instance: instance, events: events.slice(-20)}, dataType: "json"});
}
function recall(k) { try { return sessionStorage.getItem(k); } catch (e) { return null; } }
function keep(k, v) { try { sessionStorage.setItem(k, v); } catch (e) {} }

function start() {
    map = L.map("map", {maxZoom: 24, zoomControl: true}).setView([11, 78.5], 7);
    [["raster", 250], ["lines", 300], ["reference", 600], ["points", 620], ["selected", 650]].forEach(function (p) {
        map.createPane(p[0]).style.zIndex = p[1];
    });
    const google = (t) => L.tileLayer("https://mt1.google.com/vt/lyrs=" + t + "&x={x}&y={y}&z={z}",
        {maxNativeZoom: 20, maxZoom: 24, attribution: "Google"});
    const bases = {"Google Hybrid": google("y"), "Google Satellite": google("s"), "Google Map": google("m"), "Empty Basemap": L.layerGroup()};
    (bases[recall("gtBase")] || bases["Google Hybrid"]).addTo(map);
    map.on("baselayerchange", (e) => keep("gtBase", e.name));
    ["raster", "roads", "outline", "mask", "reference", "points"].forEach((g) => { groups[g] = L.layerGroup().addTo(map); });
    L.control.layers(bases, {"Rice raster": groups.raster, "OSM roads": groups.roads, "District boundary": groups.outline,
        "Exterior mask": groups.mask}, {collapsed: true}).addTo(map);
    map.attributionControl.addAttribution("Roads &copy; OpenStreetMap contributors");
    map.on("click", (e) => { if (args.adding) { add(e.latlng); } });
    map.on("zoomend", showRaster);
}
const add = (p) => emit({type: "add", kind: args.kind, lat: p.lat, lng: p.lng});

function asset(id) {
    if (!id) { return null; }
    if (!(id in assets) && Date.now() - (asked[id] || 0) > 4000) {
        asked[id] = Date.now();
        emit({type: "need"});
    }
    return assets[id] || null;
}
function fill(name, id, build) {
    if (groups[name].shown === id) { return; }
    const data = asset(id);
    groups[name].clearLayers();
    groups[name].shown = data || !id ? id : null;
    if (data) { build(data).addTo(groups[name]); }
}
const lines = (style) => (data) => L.geoJSON(data, {pane: "lines", interactive: false, style: style});

// The light raster is for the whole district, the detailed one for close views
function showRaster() {
    const name = map.getZoom() >= 15 && args.detail && asset(args.detail) ? args.detail : args.overview;
    fill("raster", name, (r) => L.imageOverlay(r.url, r.bounds, {pane: "raster"}));
}

const svg = (size, height, body) => '<svg xmlns="http://www.w3.org/2000/svg" width="' + size + '" height="' + height + '" ' + body + "</svg>";
const pin = L.divIcon({className: "", iconSize: [34, 44], iconAnchor: [17, 43], html: svg(34, 44,
    'viewBox="0 0 34 44"><path d="M17 43C17 43 32 25 32 15.500A15 14.500 0 0 0 2 15.500C2 25 17 43 17 43Z" fill="#f69730" stroke="#fff" stroke-width="1.500"/>' +
    '<path d="M17 6l2.700 5.900 6.400.700-4.800 4.300 1.400 6.300L17 20l-5.700 3.200 1.400-6.300-4.800-4.300 6.400-.700z" fill="#fff"/>')});
function hexagon(size) {
    const s = size * 2 + 6;
    return L.divIcon({className: "", iconSize: [s, s], iconAnchor: [s / 2, s / 2], html: svg(s, s,
        'viewBox="0 0 24 24"><path d="M12 1.500l9.100 5.250v10.500L12 22.500 2.900 17.250V6.750z" fill="#e00000" stroke="#fff" stroke-width="2"/>')});
}

function drawPoints() {
    groups.reference.clearLayers();
    groups.points.clearLayers();
    const red = hexagon(args.size);
    args.reference.forEach((p) => L.marker([p[1], p[2]], {icon: red, pane: "reference", interactive: false, keyboard: false}).addTo(groups.reference));
    args.points.forEach(function (p) {
        if (p[0] === args.active) {
            const marker = L.marker([p[1], p[2]], {icon: pin, pane: "selected", draggable: true, autoPan: true}).addTo(groups.points);
            marker.on("dragstart", () => { dragging = true; });
            marker.on("dragend", function () {
                dragging = false;
                const at = marker.getLatLng();
                emit({type: "move", kind: args.kind, fid: p[0], lat: at.lat, lng: at.lng});
            });
            return;
        }
        L.circleMarker([p[1], p[2]], {pane: "points", radius: args.size, color: "#ffffff", weight: 1.5, fillColor: "blue", fillOpacity: 1})
            .on("click", function (e) {
                L.DomEvent.stopPropagation(e);
                if (args.adding) { add(e.latlng); } else { emit({type: "select", kind: args.kind, fid: p[0]}); }
            }).addTo(groups.points);
    });
}

function render(next) {
    Object.assign(assets, next.assets);
    args = next;
    const box = document.getElementById("map");
    box.style.height = args.height + "px";
    post("streamlit:setFrameHeight", {height: args.height});
    if (!map) { start(); }
    map.invalidateSize();
    box.classList.toggle("adding", args.adding);
    fill("mask", args.outline && args.outline + "|mask", lines({stroke: false, fillColor: "#ffffff", fillOpacity: 1}));
    fill("outline", args.outline, lines({color: "#000000", weight: 3, fill: false}));
    fill("roads", args.roads, lines({color: "red", weight: 2, opacity: 0.5}));
    map.getPane("raster").style.opacity = args.opacity;
    if (args.focus && args.focus.token !== focused) {
        focused = args.focus.token;
        if (args.focus.bounds) {
            map.fitBounds(args.focus.bounds);
        } else {
            map.setView(args.focus.at, map.getZoom() < 15 ? 18 : map.getZoom());
        }
    }
    showRaster();
    if (!dragging) { drawPoints(); }
}

window.addEventListener("message", function (e) {
    if (e.data.type !== "streamlit:render") { return; }
    if (!window.L) {
        document.getElementById("map").textContent = "The map could not be loaded. Check the internet connection and refresh the page.";
        post("streamlit:setFrameHeight", {height: 60});
        return;
    }
    render(e.data.args);
});
post("streamlit:componentReady", {apiVersion: 1});
</script></body></html>
"""

S = st.session_state


class EditorError(Exception):
    pass


@st.cache_resource
def map_component():
    folder = Path(tempfile.mkdtemp(prefix="gt_cce_map_"))
    (folder / "index.html").write_text(MAP_HTML, encoding="utf-8")
    return components.declare_component("gt_cce_map", path=str(folder))


# Cloudflare D1
def run_sql(statements, retry=True):
    keys = st.secrets["cloudflare"]
    url = f"{API_URL}/accounts/{keys['account_id']}/d1/database/{keys['database_id']}/query"
    batch = [{"sql": sql, "params": list(params)} for sql, params in statements]
    problem = ""
    for wait in (1, 2, 0) if retry else (0,):
        try:
            response = requests.post(url, json={"batch": batch}, timeout=60,
                                     headers={"Authorization": f"Bearer {keys['api_token']}"})
            body = response.json()
            if response.ok and body.get("success"):
                return [result.get("results") or [] for result in body["result"]]
            problem = "; ".join(e.get("message", "") for e in body.get("errors") or []) or f"HTTP {response.status_code}"
            if response.status_code < 500 and response.status_code != 429:
                break
        except (requests.RequestException, ValueError) as e:
            problem = type(e).__name__
        time.sleep(wait)
    raise EditorError(f"Database error: {problem}")


def quoted(name):
    return '"' + str(name).replace('"', '""') + '"'


def points_table(kind):
    return f"points_{kind.lower()}"


def table_columns(fields):
    return ", ".join(["fid INTEGER PRIMARY KEY", *(f"{quoted(c)} {SQL_TYPES[k]}" for c, k in fields)])


@st.cache_resource
def create_tables():
    statements = [("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)", []),
                  ("CREATE TABLE IF NOT EXISTS districts (district_en TEXT PRIMARY KEY, outline TEXT, roads TEXT)", [])]
    for kind in KINDS:
        statements += [(f"CREATE TABLE IF NOT EXISTS {points_table(kind)} ({table_columns(FIXED_FIELDS)})", []),
                       ("INSERT OR IGNORE INTO settings VALUES (?, ?)", [f"fields_{kind}", json.dumps(FIXED_FIELDS)]),
                       ("INSERT OR IGNORE INTO settings VALUES (?, '0')", [f"last_fid_{kind}"])]
    run_sql(statements)
    run_sql([(f"CREATE INDEX IF NOT EXISTS {points_table(kind)}_district ON {points_table(kind)} (district_en)", []) for kind in KINDS])
    return True


@st.cache_data(ttl=60, show_spinner=False)
def overview():
    settings, districts = run_sql([("SELECT key, value FROM settings", []), ("SELECT district_en FROM districts ORDER BY district_en", [])])
    settings = {r["key"]: r["value"] for r in settings}
    return {"districts": [r["district_en"] for r in districts], "raster_link": settings.get("raster_link", ""),
            "fields": {kind: json.loads(settings[f"fields_{kind}"]) for kind in KINDS}}


# Rows travel as JSON text in chunks, so one request can carry many rows
def insert_statements(table, names, rows):
    values = ", ".join(f"json_extract(value, '$[{i}]')" for i in range(len(names)))
    sql = f"INSERT OR REPLACE INTO {quoted(table)} ({', '.join(map(quoted, names))}) SELECT {values} FROM json_each(?)"
    chunk, size = [], 0
    for row in rows:
        text = json.dumps(row, ensure_ascii=False)
        length = len(text.encode())
        if chunk and size + length > BYTES_PER_WRITE:
            yield sql, ["[" + ",".join(chunk) + "]"]
            chunk, size = [], 0
        chunk.append(text)
        size += length + 1
    if chunk:
        yield sql, ["[" + ",".join(chunk) + "]"]


# New rows go into a separate table, which replaces the old one only when it is complete
def replace_table(table, columns, names, rows, total, finish=(), progress=None):
    incoming = f"{table}_new"
    run_sql([(f"DROP TABLE IF EXISTS {incoming}", []), (f"CREATE TABLE {incoming} ({columns})", [])])
    done = 0
    for statement in insert_statements(incoming, names, rows):
        run_sql([statement])
        done += 1
        if progress:
            progress(done)
    count = run_sql([(f"SELECT COUNT(*) AS n FROM {incoming}", [])])[0][0]["n"]
    if count != total:
        raise EditorError(f"Only {count} of {total} rows arrived. Upload the file again.")
    run_sql([(f"DROP TABLE IF EXISTS {table}", []), (f"ALTER TABLE {incoming} RENAME TO {table}", []), *finish], retry=False)


def plain_value(value, kind):
    if value is None or pd.isna(value):
        return None
    if kind == "integer":
        return int(value)
    if kind == "boolean":
        return int(bool(value))
    if kind == "real":
        return float(value) if np.isfinite(value) else None
    return value.isoformat() if kind == "datetime" else str(value)


def point_rows(points, fields):
    columns = [points.index.tolist()] + [[plain_value(v, kind) for v in points[col].astype(object)] for col, kind in fields]
    return [list(row) for row in zip(*columns)]


def read_points(kind, district=None):
    fields = overview()["fields"][kind]
    # Whole numbers are read as text because very large IDs would otherwise be rounded
    columns = ["fid", *(f"CAST({quoted(c)} AS TEXT) AS {quoted(c)}" if k == "integer" else quoted(c) for c, k in fields)]
    where = "AND district_en = ?" if district else ""
    rows, last = [], -(2 ** 53)
    while True:
        page = run_sql([(f"SELECT {', '.join(columns)} FROM {points_table(kind)} WHERE fid > {last} {where} "
                         f"ORDER BY fid LIMIT {ROWS_PER_READ}", [district] if district else [])])[0]
        rows += page
        if len(page) < ROWS_PER_READ:
            break
        last = page[-1]["fid"]
    points = pd.DataFrame(rows, columns=["fid", *(c for c, _ in fields)]).set_index("fid")
    points.index = pd.Index(points.index.astype("int64"), name="FID")
    for col, k in fields:
        if k == "integer":
            points[col] = pd.array([None if pd.isna(v) else int(v) for v in points[col]], dtype="Int64")
        elif k == "boolean":
            points[col] = pd.array([None if pd.isna(v) else bool(v) for v in points[col]], dtype="boolean")
        elif k == "real":
            points[col] = pd.to_numeric(points[col]).astype(float)
        elif k == "datetime":
            points[col] = pd.to_datetime(points[col], format="ISO8601")
        else:
            points[col] = points[col].astype(object).where(points[col].notna(), None)
    return points


# Villages: which district, taluk and village a point falls in
@st.cache_resource(max_entries=8, show_spinner=False)
def district_villages(district):
    rows, last = [], 0
    while True:
        page = run_sql([(f"SELECT id, taluk_en, village_en, wkt FROM villages WHERE district_en = ? AND id > {last} "
                         "ORDER BY id LIMIT 150", [district])])[0]
        rows += page
        if len(page) < 150:
            break
        last = page[-1]["id"]
    shapes = shapely.from_wkt(np.array([r["wkt"] for r in rows], dtype=object))
    return {"names": [(r["taluk_en"], r["village_en"]) for r in rows], "shapes": shapes, "tree": shapely.STRtree(shapes)}


def without_small_holes(geom, limit=1e-4):
    parts = []
    for part in shapely.get_parts(geom):
        holes = [h for h in part.interiors if shapely.area(shapely.polygons(h)) > limit]
        parts.append(shapely.Polygon(part.exterior, holes))
    return shapely.union_all(parts)


def find_village(villages, lon, lat):
    point = shapely.Point(lon, lat)
    hits = villages["tree"].query(point, predicate="intersects")
    if len(hits):
        return villages["names"][hits.min()]
    # Not inside any village: accept only a small gap that lies within the district
    nearest = villages["tree"].nearest(point)
    if villages["shapes"][nearest].distance(point) > GAP_DEGREES:
        return None
    if "filled" not in villages:
        villages["filled"] = without_small_holes(shapely.union_all(shapely.make_valid(villages["shapes"])))
    return villages["names"][nearest] if villages["filled"].intersects(point) else None


# Statewide join: compares boxes first, then reads only the villages that can match
def locate_points(lon, lat):
    boxes = []
    while True:
        page = run_sql([(f"SELECT id, district_en, taluk_en, village_en, minx, miny, maxx, maxy FROM villages "
                         f"WHERE id > {boxes[-1]['id'] if boxes else 0} ORDER BY id LIMIT 5000", [])])[0]
        boxes += page
        if len(page) < 5000:
            break
    boxes = pd.DataFrame(boxes)
    points = shapely.points(lon, lat)
    edge = GAP_DEGREES
    tree = shapely.STRtree(shapely.box(boxes["minx"] - edge, boxes["miny"] - edge, boxes["maxx"] + edge, boxes["maxy"] + edge))
    point_no, box_no = tree.query(points)
    shapes = np.empty(len(boxes), dtype=object)
    needed = np.unique(box_no)
    for start in range(0, len(needed), 150):
        ids = boxes["id"].iloc[needed[start:start + 150]].tolist()
        rows = run_sql([("SELECT id, wkt FROM villages WHERE id IN (SELECT value FROM json_each(?))", [json.dumps(ids)])])[0]
        wkt = {r["id"]: r["wkt"] for r in rows}
        shapes[needed[start:start + 150]] = shapely.from_wkt([wkt[i] for i in ids])
    pairs = pd.DataFrame({"point": point_no, "box": box_no})
    pairs["gap"] = shapely.distance(shapes[box_no], points[point_no])
    pairs = pairs[pairs["gap"] <= GAP_DEGREES].sort_values(["point", "gap", "box"]).drop_duplicates("point")
    found = pd.DataFrame(None, index=range(len(points)), columns=VILLAGE_COLS, dtype=object)
    found.loc[pairs["point"], VILLAGE_COLS] = boxes.loc[pairs["box"], VILLAGE_COLS].to_numpy()
    return found


# Admin uploads
def open_gpkg(upload, geometry, columns=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.gpkg"
        path.write_bytes(upload.getbuffer())
        try:
            layers = [str(n) for n, g in pyogrio.list_layers(path) if g and (geometry in str(g) or "Unknown" in str(g))]
        except Exception:
            raise EditorError(f"{upload.name} is not a readable GeoPackage.") from None
        if not layers:
            raise EditorError(f"{upload.name} has no {geometry.lower()} layer.")
        info = pyogrio.read_info(path, layer=layers[0])
        missing = [c for c in columns or [] if c not in info["fields"]]
        if missing:
            raise EditorError(f"{upload.name} has no column named {', '.join(missing)}. It has: {', '.join(info['fields'])}.")
        gdf = pyogrio.read_dataframe(path, layer=layers[0], columns=columns, fid_as_index=True)
    if gdf.crs is None:
        raise EditorError(f"{upload.name} has no coordinate system.")
    if gdf.geometry.name != "geometry":
        gdf = gdf.rename_geometry("geometry")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        raise EditorError(f"{upload.name} has no {geometry.lower()}s.")
    return gdf.to_crs(4326), info


def village_rows(gdf):
    for start in range(0, len(gdf), 500):
        part = gdf.iloc[start:start + 500]
        shapes = shapely.force_2d(part.geometry.values)
        texts = shapely.to_wkt(shapes, rounding_precision=6)
        names = part[VILLAGE_COLS].to_numpy().tolist()
        for i, (name, box, text) in enumerate(zip(names, shapely.bounds(shapes).tolist(), texts), start + 1):
            tolerance = 0.00001
            while len(text) > 1_900_000:
                text = shapely.to_wkt(shapely.simplify(shapes[i - start - 1], tolerance), rounding_precision=6)
                tolerance *= 2
            yield [i, *name, *box, text]


def upload_villages(upload, progress):
    progress(0.02, "Reading the village file")
    gdf, _ = open_gpkg(upload, "Polygon", VILLAGE_COLS)
    for col in VILLAGE_COLS:
        gdf[col] = gdf[col].astype(object).where(gdf[col].notna(), "Unknown").astype(str).str.strip().replace("", "Unknown")
    bad = ~shapely.is_valid(gdf.geometry.values)
    if bad.any():
        repaired = gdf.geometry.values.copy()
        repaired[bad] = shapely.make_valid(repaired[bad])
        gdf = gdf.set_geometry(gpd.GeoSeries(repaired, index=gdf.index, crs=4326))
    progress(0.08, "Making district outlines")
    outlines = []
    for name, group in gdf.groupby("district_en"):
        outline = without_small_holes(shapely.union_all(group.geometry.values))
        outlines.append([name, shapely.to_wkt(shapely.make_valid(shapely.simplify(outline, OUTLINE_DEGREES)), rounding_precision=6), None])
    chunks = max(1, int(shapely.get_num_coordinates(gdf.geometry.values).sum() * 21 / BYTES_PER_WRITE))
    replace_table(
        "villages", "id INTEGER PRIMARY KEY, district_en TEXT, taluk_en TEXT, village_en TEXT, "
        "minx REAL, miny REAL, maxx REAL, maxy REAL, wkt TEXT",
        ["id", *VILLAGE_COLS, "minx", "miny", "maxx", "maxy", "wkt"], village_rows(gdf), len(gdf),
        finish=[("CREATE INDEX villages_district ON villages (district_en)", []), ("DELETE FROM districts", []),
                *insert_statements("districts", ["district_en", "outline", "roads"], outlines)],
        progress=lambda n: progress(min(0.1 + 0.8 * n / chunks, 0.9), "Uploading villages"),
    )
    district_villages.clear()
    message = f"{len(gdf)} villages in {len(outlines)} districts uploaded"
    for kind in KINDS:
        points = read_points(kind)
        if len(points):
            progress(0.93, f"Updating village names of {kind} points")
            outside = store_points(kind, points, overview()["fields"][kind], keep_outside=True)
            message += f". {kind} points updated" + (f", {len(outside)} are outside all villages" if len(outside) else "")
    return message


# Fills district, taluk and village by location, then replaces all points of this kind
def store_points(kind, points, fields, keep_outside=False):
    found = locate_points(points["Longitude"].to_numpy(), points["Latitude"].to_numpy()).set_axis(points.index)
    inside = found["district_en"].notna()
    points = points.copy()
    points.loc[inside, VILLAGE_COLS] = found.loc[inside, VILLAGE_COLS]
    outside = points[~inside]
    stored = points if keep_outside else points[inside]
    if stored.empty:
        raise EditorError(f"None of the {kind} points falls inside a village.")
    replace_table(points_table(kind), table_columns(fields), ["fid", *(c for c, _ in fields)], point_rows(stored, fields), len(stored),
                  finish=[("INSERT OR REPLACE INTO settings VALUES (?, ?)", [f"fields_{kind}", json.dumps(fields, ensure_ascii=False)]),
                          ("INSERT OR REPLACE INTO settings VALUES (?, ?)", [f"last_fid_{kind}", str(int(points.index.max()))]),
                          (f"CREATE INDEX IF NOT EXISTS {points_table(kind)}_district ON {points_table(kind)} (district_en)", [])])
    return outside


def upload_points(kind, upload):
    gdf, info = open_gpkg(upload, "Point")
    kinds = {}
    for col, ogr, subtype in zip(info["fields"], info["ogr_types"], info["ogr_subtypes"]):
        kinds[col] = ("boolean" if subtype == "OFSTBoolean" else "integer" if ogr in ("OFTInteger", "OFTInteger64")
                      else "real" if ogr == "OFTReal" else "datetime" if ogr in ("OFTDate", "OFTDateTime") else "text")
    spots = gdf.geometry.centroid if gdf.geom_type.ne("Point").any() else gdf.geometry
    gdf["geometry"] = spots
    # An attribute named fid is the ID; old location columns are dropped and filled again from the villages
    for col in [c for c in gdf.columns if c.lower() == "fid"]:
        ids = pd.to_numeric(gdf[col], errors="coerce")
        if ids.notna().all() and ids.is_unique and (ids % 1 == 0).all():
            gdf.index = ids.astype("int64")
    drop = re.compile(r"^(fid|(district|taluk|village)(_?(en|name))?|lat|latitude|lon|long|longitude|last_edited_by)$", re.I)
    extra = [c for c in info["fields"] if not drop.match(c)]
    if len(extra) > 90:
        raise EditorError(f"{upload.name} has {len(extra)} columns. The limit is 90.")
    points = pd.DataFrame({"Longitude": spots.x, "Latitude": spots.y}, index=gdf.index)
    for col in VILLAGE_COLS:
        points[col] = None
    points["Last_Edited_By"] = "N/A"
    for col in extra:
        points[col] = gdf[col]
    points.index = pd.Index(points.index.astype("int64"), name="FID")
    points = points.sort_index()
    fields = FIXED_FIELDS + [[c, kinds[c]] for c in extra]
    outside = store_points(kind, points, fields)
    return len(points) - len(outside), outside


def clear_points(kind, district):
    where, params = ("WHERE district_en = ?", [district]) if district else ("", [])
    run_sql([(f"DELETE FROM {points_table(kind)} {where}", params)])


def points_file(kind, extension):
    points = read_points(kind)
    if extension == "csv":
        return points.reset_index().to_csv(index=False).encode("utf-8-sig")
    gdf = gpd.GeoDataFrame(points.reset_index(names="fid"), geometry=gpd.points_from_xy(points["Longitude"], points["Latitude"]), crs=4326)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "points.gpkg"
        pyogrio.write_dataframe(gdf, path, layer=kind, driver="GPKG", geometry_type="Point")
        return path.read_bytes()


# Roads: read from OpenStreetMap once for each district, then kept in D1
def download_roads(outline):
    west, south, east, north = outline.bounds
    query = (f'[out:json][timeout:30];way["highway"~"^(motorway|trunk|primary|secondary)$"]({south},{west},{north},{east});out geom;')
    response = requests.post(ROADS_URL, data={"data": query}, timeout=40,
                             headers={"User-Agent": "TamilNadu-GT-CCE-Point-Editor/1.0", "Accept": "application/json"})
    response.raise_for_status()
    ways = [[(p["lon"], p["lat"]) for p in way["geometry"]] for way in response.json()["elements"] if len(way.get("geometry", [])) > 1]
    roads = shapely.intersection(shapely.multilinestrings([shapely.linestrings(w) for w in ways]), outline) if ways else shapely.MultiLineString()
    tolerance = 0.00005
    while True:
        text = shapely.to_wkt(shapely.simplify(roads, tolerance), rounding_precision=5)
        if len(text) < 1_500_000:
            return text
        tolerance *= 2


# Raster: a public Google Drive file, downloaded once while the app is running
def drive_id(link):
    match = re.search(r"/d/([\w-]{15,})", link) or re.search(r"[?&]id=([\w-]{15,})", link)
    if not match:
        raise EditorError("This is not a Google Drive file link.")
    return match.group(1)


@st.cache_resource(max_entries=1, show_spinner=False)
def raster_file(link):
    path = Path(tempfile.mkdtemp(prefix="gt_cce_raster_")) / "raster.tif"
    for url in DRIVE_URLS:
        try:
            with requests.get(url.format(id=drive_id(link)), stream=True, timeout=60) as response:
                if not response.ok or "text/html" in response.headers.get("content-type", ""):
                    continue
                with path.open("wb") as file:
                    for chunk in response.iter_content(1 << 20):
                        file.write(chunk)
            with rasterio.open(path) as source:
                if source.crs is None:
                    raise EditorError("The raster has no coordinate system.")
            return str(path)
        except (requests.RequestException, rasterio.errors.RasterioError):
            continue
    raise EditorError("The raster could not be read from Google Drive. Share it as 'Anyone with the link' and check that it is a .tif file.")


def web_mercator(lon, lat):
    radius = 6378137.0
    return np.radians(lon) * radius, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * radius


def lat_lng(x, y):
    radius = 6378137.0
    return [float(np.degrees(2 * np.arctan(np.exp(y / radius)) - np.pi / 2)), float(np.degrees(x / radius))]


@st.cache_data(max_entries=300, show_spinner=False)
def raster_image(link, bounds, pixels, outline_wkt):
    west, south, east, north = bounds
    left, bottom = web_mercator(west, south)
    right, top = web_mercator(east, north)
    scale = max(right - left, top - bottom) / pixels
    width, height = max(1, round((right - left) / scale)), max(1, round((top - bottom) / scale))
    transform = from_bounds(left, bottom, right, top, width, height)
    cells = np.zeros((height, width), dtype="uint8")
    with rasterio.open(raster_file(link)) as source:
        window = np.full((height, width), np.nan, dtype="float32")
        reproject(rasterio.band(source, 1), window, dst_transform=transform, dst_crs="EPSG:3857",
                  dst_nodata=np.nan, resampling=Resampling.nearest)
    cells[window == RASTER_VALUE] = 1
    outline = shapely.transform(shapely.from_wkt(outline_wkt), lambda xy: np.column_stack(web_mercator(xy[:, 0], xy[:, 1])))
    cells[geometry_mask([mapping(outline)], (height, width), transform)] = 0
    if not cells.any():
        return None
    image = Image.fromarray(cells, mode="P")
    image.putpalette([0, 0, 0, *RASTER_RGB])
    data = io.BytesIO()
    image.save(data, "PNG", transparency=0, bits=1)
    return {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode(),
            "bounds": [lat_lng(left, bottom), lat_lng(right, top)]}


# Login
@st.cache_resource
def failed_logins():
    return {}


def check_login(username, password):
    failures = failed_logins()
    name = username.strip().casefold()
    count, last = failures.get(name, (0, 0))
    if count >= 5 and time.time() - last < 300:
        raise EditorError("Too many wrong attempts. Try again after 5 minutes.")
    for role in ("admins", "users"):
        for known, secret in st.secrets.get(role, {}).items():
            if known.casefold() == name and hmac.compare_digest(str(secret).encode(), password.encode()):
                failures.pop(name, None)
                return known, role == "admins"
    failures[name] = (count + 1 if time.time() - last < 300 else 1, time.time())
    raise EditorError("Wrong username or password.")


# District locks, shared by everyone using the app
@st.cache_resource
def shared_locks():
    return {"guard": threading.Lock(), "districts": {}, "admin": None}


def session_id():
    return get_script_run_ctx().session_id


def is_connected(entry):
    return get_instance().is_active_session(entry["session"])


def unsaved_count(doc):
    return sum(len(layer["changed"]) + len(layer["deleted"]) for layer in doc["layers"].values())


def can_open(entry, user):
    if entry is None or time.time() - entry["seen"] > LOCK_MINUTES * 60:
        return True
    if is_connected(entry):
        return entry["session"] == session_id()
    return entry["user"].lower() == user.lower() or not unsaved_count(entry["doc"])


def open_district(user, name):
    locks = shared_locks()
    with locks["guard"]:
        if locks["admin"]:
            raise EditorError(f"{locks['admin']} is updating the data. Try again in a few minutes.")
        districts = locks["districts"]
        for other, entry in list(districts.items()):
            if other == name or entry["user"].lower() != user.lower() or can_open(entry, ""):
                continue
            if is_connected(entry):
                raise EditorError(f"{user} already has {other} open. One user can edit one district at a time.")
            raise EditorError(f"You have unsaved edits in {other}. Open {other} first.")
        entry = districts.get(name)
        if not can_open(entry, user):
            raise EditorError(f"{name} is being edited by {entry['user']}. Choose another district.")
        # After a page refresh the same user gets the unsaved edits back
        if entry is not None and entry["user"].lower() == user.lower() and unsaved_count(entry["doc"]):
            entry.update(session=session_id(), seen=time.time())
        else:
            # The district is reserved first, then its data is read outside the guard
            entry = {"user": user, "session": session_id(), "seen": time.time(), "doc": {"layers": {}}}
            districts[name] = entry
    if not entry["doc"]["layers"]:
        try:
            entry["doc"] = read_district(name)
        except Exception:
            districts.pop(name, None)
            raise
    S.update(district=name, adding=False, sent=set(), focus={"token": time.time(), "bounds": None}, last_event=("", 0), rounds=0)


def current_entry():
    entry = shared_locks()["districts"].get(S.get("district"))
    if entry is None or entry["session"] != session_id():
        return None
    entry["seen"] = time.time()
    return entry


def leave_district():
    locks = shared_locks()
    with locks["guard"]:
        entry = locks["districts"].get(S.get("district"))
        if entry and entry["session"] == session_id():
            del locks["districts"][S["district"]]
    S.pop("district", None)


# Admin changes need every affected district to be free, and keep them closed until finished
def with_data_reserved(action, district=None):
    locks = shared_locks()
    with locks["guard"]:
        if locks["admin"]:
            raise EditorError(f"{locks['admin']} is already updating the data.")
        busy = [f"{n} ({e['user']})" for n, e in locks["districts"].items() if district in (None, n) and not can_open(e, "")]
        if busy:
            raise EditorError(f"Being edited now: {', '.join(busy)}. Try again when free.")
        for name in list(locks["districts"]):
            if district in (None, name):
                del locks["districts"][name]
        locks["admin"] = S["user"]
    try:
        return action()
    finally:
        overview.clear()
        points_count.clear()
        locks["admin"] = None


# Opening and saving a district
def read_district(name):
    row = run_sql([("SELECT outline, roads FROM districts WHERE district_en = ?", [name])])[0][0]
    outline, roads = shapely.from_wkt(row["outline"]), row["roads"]
    if roads is None:
        try:
            roads = download_roads(outline)
            run_sql([("UPDATE districts SET roads = ? WHERE district_en = ?", [roads, name])])
        except Exception:
            notify("OpenStreetMap is busy, so the roads are not shown now", ":material/warning:")
    layers = {}
    for kind in KINDS:
        points = read_points(kind, name)
        layers[kind] = {"points": points, "fields": overview()["fields"][kind], "changed": set(), "deleted": set(),
                        "active": int(points.index[0]) if len(points) else None}
    return {"name": name, "outline": outline, "roads": shapely.from_wkt(roads) if roads else None,
            "villages": district_villages(name), "layers": layers, "stamp": f"{name}|{time.time()}"}


def save_district(doc, user):
    statements, saved = [], {}
    for kind, layer in doc["layers"].items():
        points, changed = layer["points"].copy(), sorted(layer["changed"])
        if changed:
            points.loc[changed, "Last_Edited_By"] = user
            statements += insert_statements(points_table(kind), ["fid", *(c for c, _ in layer["fields"])],
                                            point_rows(points.loc[changed], layer["fields"]))
        if layer["deleted"]:
            statements.append((f"DELETE FROM {points_table(kind)} WHERE fid IN (SELECT value FROM json_each(?))",
                               [json.dumps(sorted(layer["deleted"]))]))
        saved[kind] = points
    run_sql(statements)
    for kind, points in saved.items():
        doc["layers"][kind].update(points=points, changed=set(), deleted=set())


# Edits
def notify(message, icon=":material/check_circle:"):
    S.setdefault("messages", []).append((message, icon))


def look_at(layer):
    if layer["active"] is not None:
        row = layer["points"].loc[layer["active"]]
        S["focus"] = {"token": time.time(), "at": [row["Latitude"], row["Longitude"]]}


def move_point(doc, layer, fid, lat, lon):
    if fid not in layer["points"].index:
        return
    village = find_village(doc["villages"], lon, lat)
    if village is None:
        notify(f"Point {fid} cannot be moved outside {doc['name']}", ":material/warning:")
        return
    points = layer["points"].copy()
    old = points.at[fid, "village_en"]
    points.loc[fid, ["Longitude", "Latitude"]] = [round(lon, 7), round(lat, 7)]
    points.loc[fid, VILLAGE_COLS] = [doc["name"], *village]
    layer["points"] = points
    layer["changed"].add(fid)
    notify(f"Point {fid} moved" + (f" from {old} to {village[1]}" if old != village[1] else f" within {village[1]}"))


def add_point(doc, kind, lat, lon):
    layer = doc["layers"][kind]
    village = find_village(doc["villages"], lon, lat)
    if village is None:
        notify(f"Click inside {doc['name']} to add a point", ":material/warning:")
        return
    # D1 hands out the number, so two users can never get the same FID
    fid = int(run_sql([("UPDATE settings SET value = CAST(value AS INTEGER) + 1 WHERE key = ? RETURNING value", [f"last_fid_{kind}"])])[0][0]["value"])
    values = {c: None for c, _ in layer["fields"]}
    values.update({c: v for c, v in NEW_POINT_VALUES.items() if c in values})
    values.update(Longitude=round(lon, 7), Latitude=round(lat, 7), district_en=doc["name"], taluk_en=village[0], village_en=village[1])
    row = pd.DataFrame([values], index=pd.Index([fid], name="FID"))
    points = layer["points"]
    row = row.astype({c: points[c].dtype for c in points.columns})
    layer["points"] = pd.concat([points, row]) if len(points) else row
    layer["changed"].add(fid)
    layer["active"] = fid
    S["adding"] = False
    notify(f"{kind} point {fid} added in {village[1]}")


# Actions arrive from the map as a numbered list; each one is handled once
def handle_map_events(doc):
    value = S.get("map") or {}
    instance, last = S["last_event"]
    if value.get("instance") != instance:
        last = 0
    for event in value.get("events", []):
        if event["seq"] <= last:
            continue
        last = event["seq"]
        S["rounds"] += 1
        layer = doc["layers"].get(event.get("kind"))
        try:
            if event["type"] == "need":
                S["sent"] = set()
            elif event["type"] == "select" and event["fid"] in layer["points"].index:
                layer["active"] = event["fid"]
            elif event["type"] == "move":
                move_point(doc, layer, event["fid"], event["lat"], event["lng"])
            elif event["type"] == "add" and S["adding"]:
                add_point(doc, event["kind"], event["lat"], event["lng"])
        except EditorError as e:
            notify(str(e), ":material/error:")
    S["last_event"] = (value.get("instance", ""), last)


# Button actions
def move(layer, step):
    S["adding"] = False
    fids = layer["points"].index.tolist()
    layer["active"] = fids[(fids.index(layer["active"]) + step) % len(fids)]
    look_at(layer)


def find(layer):
    text = S.get("find_text", "").strip()
    if not text:
        return
    S["find_text"], S["adding"] = "", False
    if text.isdigit() and int(text) in layer["points"].index:
        layer["active"] = int(text)
        look_at(layer)
    else:
        notify(f"No point has FID {text} here", ":material/warning:")


def save(doc):
    count = unsaved_count(doc)
    try:
        save_district(doc, S["user"])
        notify(f"{doc['name']} saved ({count} changes)")
        return True
    except Exception as e:
        notify(f"Not saved: {e}", ":material/error:")
    return False


@st.dialog("Delete point")
def confirm_delete(kind, layer):
    fid = layer["active"]
    st.write(f"Delete {kind} point {fid}?")
    yes, no = st.columns(2)
    if yes.button("Delete", type="primary", width="stretch"):
        fids = layer["points"].index.tolist()
        position = fids.index(fid)
        layer["points"] = layer["points"].drop(index=fid)
        fids.remove(fid)
        layer["active"] = fids[min(position, len(fids) - 1)] if fids else None
        layer["changed"].discard(fid)
        layer["deleted"].add(fid)
        notify(f"{kind} point {fid} deleted")
        st.rerun()
    if no.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Unsaved edits")
def confirm_leave(doc):
    st.write(f"You have {unsaved_count(doc)} unsaved changes in {doc['name']}.")
    yes, no = st.columns(2)
    leaving = False
    if yes.button("Save and leave", type="primary", width="stretch"):
        leaving = save(doc)
        if not leaving:
            st.rerun()
    if no.button("Leave without saving", width="stretch"):
        leaving = True
    if leaving:
        leave_district()
        if S.get("closing"):
            log_out()
        st.rerun()


# Pages
def log_out():
    for key in ("user", "admin", "closing"):
        S.pop(key, None)


def login_page():
    _, middle, _ = st.columns([1, 0.6, 1])
    with middle:
        st.subheader("GT and CCE Point Editor")
        with st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", width="stretch"):
                try:
                    S["user"], S["admin"] = check_login(username, password)
                    st.rerun()
                except EditorError as e:
                    st.error(str(e))


def start_page():
    _, middle, _ = st.columns([1, 0.9, 1])
    with middle:
        title, button = st.columns([3, 1], vertical_alignment="center")
        title.subheader("GT and CCE Point Editor")
        if button.button("Log out", width="stretch"):
            log_out()
            st.rerun()
        try:
            create_tables()
            data = overview()
        except EditorError as e:
            st.error(str(e))
            return
        if not S["admin"]:
            open_section(data)
            return
        tabs = st.tabs(["Edit", "GT", "CCE", "Villages", "Raster"])
        with tabs[0]:
            open_section(data)
        for tab, kind in zip(tabs[1:3], KINDS):
            with tab:
                points_section(kind, data)
        with tabs[3]:
            villages_section(data)
        with tabs[4]:
            raster_section(data)


def open_section(data):
    if not data["districts"]:
        st.info("The village file has not been uploaded yet.")
        return
    name = st.selectbox("District", data["districts"], index=None, placeholder="Choose a district", key="open_name")
    if st.button("Start editing", type="primary", width="stretch", disabled=not name):
        try:
            with st.spinner(f"Opening {name}. The first time takes longer, because the roads are downloaded."):
                open_district(S["user"], name)
            st.rerun()
        except Exception as e:
            st.error(str(e))
    busy = [f"{n} ({e['user']})" for n, e in sorted(shared_locks()["districts"].items()) if not can_open(e, S["user"])]
    if busy:
        st.caption(f"Being edited now: {', '.join(busy)}")

@st.cache_data(ttl=600, show_spinner=False)
def points_count(kind):
    return run_sql([(f"SELECT COUNT(*) AS n FROM {points_table(kind)}", [])])[0][0]["n"]

def points_section(kind, data):
    if not data["districts"]:
        st.info("Upload the village file first.")
        return
    try:
        count = points_count(kind)
    except EditorError as e:
        st.error(str(e))
        return
    st.write(f"**{count}** {kind} points in the database")
    round_key = f"round_{kind}"
    S.setdefault(round_key, 0)
    file = st.file_uploader(f"{kind} points for all districts (GPKG)", "gpkg", key=f"file_{kind}_{S[round_key]}")
    agreed = True
    if file and count:
        st.warning(f"This replaces all {count} {kind} points and every edit made to them.")
        agreed = st.checkbox("Replace them", key=f"agree_{kind}_{S[round_key]}")
    if st.button(f"Upload {kind}", type="primary", width="stretch", disabled=not file or not agreed):
        try:
            with st.spinner("Finding the village of each point"):
                stored, outside = with_data_reserved(lambda: upload_points(kind, file))
            S[f"result_{kind}"] = (f"{stored} {kind} points uploaded", outside)
            S[round_key] += 1
            st.rerun()
        except Exception as e:
            st.error(str(e))
    if f"result_{kind}" in S:
        message, outside = S[f"result_{kind}"]
        st.success(message)
        if len(outside):
            st.warning(f"{len(outside)} points are outside all villages and were not uploaded")
            st.dataframe(outside[["Longitude", "Latitude"]], width="stretch")
    if not count:
        return
    left, right = st.columns(2)
    left.download_button("Download GPKG", lambda: points_file(kind, "gpkg"), f"{kind}_points.gpkg", "application/geopackage+sqlite3",
                         width="stretch", on_click="ignore", key=f"gpkg_{kind}")
    right.download_button("Download CSV", lambda: points_file(kind, "csv"), f"{kind}_points.csv", "text/csv",
                          width="stretch", on_click="ignore", key=f"csv_{kind}")
    left, right = st.columns(2, vertical_alignment="bottom")
    district = left.selectbox("Clear points", ["All districts", *data["districts"]], index=None, placeholder="Choose", key=f"clear_{kind}")
    if right.button(f"Clear {kind}", width="stretch", disabled=not district, key=f"clear_button_{kind}"):
        confirm_clear(kind, None if district == "All districts" else district)


@st.dialog("Clear points")
def confirm_clear(kind, district):
    st.write(f"Delete all {kind} points of **{district or 'all districts'}** from the database? Download them first if you still need them.")
    yes, no = st.columns(2)
    if yes.button("Clear", type="primary", width="stretch"):
        try:
            with_data_reserved(lambda: clear_points(kind, district), district)
            S.pop(f"result_{kind}", None)
            notify(f"{kind} points of {district or 'all districts'} cleared")
            st.rerun()
        except EditorError as e:
            st.error(str(e))
    if no.button("Cancel", width="stretch"):
        st.rerun()


def villages_section(data):
    st.write(f"**{len(data['districts'])}** districts in the database")
    file = st.file_uploader(f"Village boundaries (GPKG) with {', '.join(VILLAGE_COLS)}", "gpkg", key="file_villages")
    if data["districts"] and file:
        st.info("This replaces the village boundaries. The names of all GT and CCE points are then updated by location.")
    if st.button("Upload villages", type="primary", width="stretch", disabled=not file):
        bar = st.progress(0.0)
        try:
            message = with_data_reserved(lambda: upload_villages(file, lambda part, text: bar.progress(part, text)))
            bar.empty()
            S["result_villages"] = message
            st.rerun()
        except Exception as e:
            bar.empty()
            st.error(str(e))
    if "result_villages" in S:
        st.success(S["result_villages"])


def raster_section(data):
    link = st.text_input("Google Drive link of the raster (.tif)", value=data["raster_link"], placeholder="https://drive.google.com/file/d/...")
    st.caption("Share the file as 'Anyone with the link'. Leave the box empty to show no raster.")
    if st.button("Save link", type="primary", width="stretch", disabled=link.strip() == data["raster_link"]):
        try:
            if link.strip():
                with st.spinner("Downloading the raster to check it"):
                    raster_file(link.strip())
            run_sql([("INSERT OR REPLACE INTO settings VALUES ('raster_link', ?)", [link.strip()])])
            overview.clear()
            notify("Raster link saved")
            st.rerun()
        except EditorError as e:
            st.error(str(e))


def attributes_panel(layer):
    if layer["active"] is None:
        return
    row = layer["points"].loc[layer["active"]]
    values = ["-" if pd.isna(v) else html.escape(str(v).strip()) for v in row]
    values = [f'<a href="{v}" target="_blank">{v}</a>' if v.startswith(("http://", "https://")) else v for v in values]
    items = [("FID", layer["active"]), *zip(row.index, values)]
    lines = "".join(f"<div><b>{html.escape(str(k))}</b><br>{v}</div>" for k, v in items)
    with st.sidebar.expander("Attributes"):
        st.markdown(f"<div class='attributes'>{lines}</div>", unsafe_allow_html=True)


def sidebar(doc):
    with st.sidebar:
        st.markdown(f"**{html.escape(doc['name'])}**  \n{html.escape(S['user'])}")
        for label, closing in (("Change district", False), ("Close app", True)):
            if st.button(label, width="stretch"):
                S["closing"] = closing
                if unsaved_count(doc):
                    confirm_leave(doc)
                else:
                    leave_district()
                    if closing:
                        log_out()
                    st.rerun()
        size = st.slider("Point size", 4, 20, POINT_SIZE)
        opacity = st.slider("Raster opacity", 0.0, 1.0, RASTER_OPACITY, 0.1)
        height = st.slider("Map height", 400, 1100, MAP_HEIGHT, 20)
    return size, opacity, height


def info_line(doc, kind, layer):
    fids = layer["points"].index
    if layer["active"] is None:
        text = f"<span>No {kind} points in this district yet. Use Add to place one.</span>"
    else:
        row = layer["points"].loc[layer["active"]]
        facts = {"District": row["district_en"], "Taluk": row["taluk_en"], "Village": row["village_en"], "Last editor": row["Last_Edited_By"]}
        text = f"<span><b>FID {layer['active']}</b> ({fids.get_loc(layer['active']) + 1} of {len(fids)})</span>"
        text += "".join(f"<span><b>{k}:</b> {'-' if pd.isna(v) else html.escape(str(v))}</span>" for k, v in facts.items())
    if unsaved_count(doc):
        text += f"<span class='unsaved'>{unsaved_count(doc)} not saved</span>"
    if S["adding"]:
        text += f"<span class='hint'>Click on the map to place the new {kind} point.</span>"
    st.markdown(f"<div class='info'>{text}</div>", unsafe_allow_html=True)


# Large map pieces are sent to the browser once and then only named
def map_pieces(doc, layer):
    stamp, pieces = doc["stamp"], {}
    west, south, east, north = doc["outline"].bounds
    names = {"outline": f"{stamp}|outline", "roads": f"{stamp}|roads" if doc["roads"] is not None and not doc["roads"].is_empty else None,
             "overview": None, "detail": None}
    if names["outline"] not in S["sent"]:
        outside = shapely.box(west - 5, south - 5, east + 5, north + 5).difference(doc["outline"])
        pieces[names["outline"]] = mapping(doc["outline"])
        pieces[f"{names['outline']}|mask"] = mapping(outside)
    if names["roads"] and names["roads"] not in S["sent"]:
        pieces[names["roads"]] = mapping(doc["roads"])

    link = overview()["raster_link"]
    if link and not doc.get("raster_failed"):
        areas = {"overview": ((west, south, east, north), OVERVIEW_PIXELS)}
        if layer["active"] is not None:
            # The window moves in steps, so nearby points share one image
            half, step = DETAIL_KM / 2 / 111, DETAIL_KM / 6 / 111
            row = layer["points"].loc[layer["active"]]
            lon, lat = round(row["Longitude"] / step) * step, round(row["Latitude"] / step) * step
            areas["detail"] = ((lon - half, lat - half, lon + half, lat + half), DETAIL_PIXELS)
        try:
            for part, (bounds, pixels) in areas.items():
                image = raster_image(link, tuple(round(b, 6) for b in bounds), pixels, shapely.to_wkt(doc["outline"]))
                if image:
                    names[part] = f"{stamp}|{link}|{part}|{bounds}"
                    if names[part] not in S["sent"]:
                        pieces[names[part]] = image
        except Exception as e:
            doc["raster_failed"] = True
            st.toast(f"The raster is not shown: {e}", icon=":material/warning:")
    S["sent"].update(pieces)
    return names, pieces


def editor_page(doc):
    S["closing"] = False
    handle_map_events(doc)
    size, opacity, height = sidebar(doc)
    with st.container(key="top"):
        left, right = st.columns([1, 9], vertical_alignment="center")
        kind = left.segmented_control("Points", KINDS, default=KINDS[0], required=True, key="kind", label_visibility="collapsed",
                                      on_change=lambda: S.update(adding=False))
        layer = doc["layers"][kind]
        with right:
            info_line(doc, kind, layer)
    attributes_panel(layer)

    names, pieces = map_pieces(doc, layer)
    if S["focus"].get("bounds", 0) is None:
        west, south, east, north = doc["outline"].bounds
        S["focus"]["bounds"] = [[south, west], [north, east]]
    other = doc["layers"][next(k for k in KINDS if k != kind)]
    spots = {k: [[int(f), float(a), float(b)] for f, a, b in zip(p.index, p["Latitude"], p["Longitude"])]
             for k, p in (("points", layer["points"]), ("reference", other["points"]))}
    map_component()(key="map", kind=kind, active=layer["active"], adding=S["adding"], size=size, opacity=opacity, height=height,
                    focus=S["focus"], assets=pieces, rounds=S["rounds"], **names, **spots)

    has_point = layer["active"] is not None
    with st.container(key="bar"):
        bar = st.columns([1, 1, 1.3, 0.8, 1, 1, 1.4], gap="small", vertical_alignment="center")
        bar[0].button("Prev", key="prev", width="stretch", on_click=move, args=(layer, -1), disabled=not has_point)
        bar[1].button("Next", key="next", width="stretch", on_click=move, args=(layer, 1), disabled=not has_point)
        bar[2].text_input("Find", key="find_text", placeholder="FID", label_visibility="collapsed", on_change=find, args=(layer,))
        bar[3].button("Find", key="find", width="stretch", on_click=find, args=(layer,))
        bar[4].button("Cancel add" if S["adding"] else "Add", key="add", width="stretch", on_click=lambda: S.update(adding=not S["adding"]))
        if bar[5].button("Delete", key="delete", width="stretch", disabled=not has_point):
            confirm_delete(kind, layer)
        count = unsaved_count(doc)
        if bar[6].button(f"Save ({count})" if count else "Save", key="save", width="stretch", disabled=not count):
            save(doc)
            st.rerun()


def run_app():
    st.set_page_config("GT and CCE Point Editor", layout="wide")
    st.markdown(CSS.replace("BAR_COLOR", "#0e1117" if st.context.theme.type == "dark" else "#ffffff"), unsafe_allow_html=True)
    try:
        ready = all(st.secrets["cloudflare"].get(k) for k in ("account_id", "database_id", "api_token")) and st.secrets["admins"]
    except (KeyError, FileNotFoundError):
        ready = False
    if not ready:
        st.error("secrets.toml needs the cloudflare, admins and users sections.")
        return
    if S.get("user") and S.get("district"):
        entry = current_entry()
        if entry:
            editor_page(entry["doc"])
            show_messages()
            return
        st.warning(f"{S.pop('district')} was released after {LOCK_MINUTES} minutes without activity, or because the data was updated.")
    show_messages()
    if S.get("user"):
        start_page()
    else:
        login_page()


def show_messages():
    for message, icon in S.pop("messages", []):
        st.toast(message, icon=icon)


run_app()
