//! Shared HTML/JS bridge protocol for `nsh-map.mapview` native WebView adapters.

use serde::{Deserialize, Serialize};

use crate::types::{LngLat, MapCamera, MapMarker, MapPolyline};

/// Complete state snapshot pushed to host `NativeView` map adapters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeMapState {
    /// Current camera configuration.
    pub camera: MapCamera,
    /// Optional slippy-map tile URL template.
    pub tile_url_template: Option<String>,
    /// Active marker overlays.
    pub markers: Vec<MapMarker>,
    /// Active polyline overlays.
    pub polylines: Vec<MapPolyline>,
    /// Optional raw GeoJSON document string.
    pub geojson: Option<String>,
    /// Whether interactive pointer/wheel gestures are enabled.
    pub interactive: bool,
}

/// Builds a self-contained HTML document implementing the `window.__nshMap` prop/command
/// receiver and `window.__nshEmit(eventName, payload)` event bridge for native WebView adapters.
///
/// Renders Web Mercator slippy-map tiles, GeoJSON, polylines, and markers onto an HTML5 `<canvas>`
/// inside the host WebView so it operates offline or against custom tile servers with zero CDN dependencies.
pub fn build_native_map_html() -> &'static str {
    r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1.0,user-scalable=no" />
<style>
  html, body, #map { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #eaf0f6; }
  canvas { display: block; width: 100%; height: 100%; touch-action: none; }
</style>
</head>
<body>
<div id="map"><canvas id="c"></canvas></div>
<script>
(function() {
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  const TILE = 256;
  const MAX_LAT = 85.05112878;
  const DRAG_THRESHOLD_PX = 2;
  const MARKER_HIT_RADIUS_PX = 14;
  function markerSize(m) {
    const size = Number(m && m.size);
    return Number.isFinite(size) && size > 0 ? Math.min(256, size) : 18;
  }
  const TILE_RETRY_MS = 1000;
  const TILE_CACHE_CAPACITY = 64;
  const MAX_STROKE_WIDTH_PX = 256;
  const MAX_POINT_RADIUS_PX = 256;
  const MAX_PERIODIC_COPIES = 65536;
  const state = {
    camera: { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null },
    tileUrlTemplate: null,
    hostManagedTiles: false,
    tileData: Object.create(null),
    markers: [],
    polylines: [],
    geojson: null,
    parsedGeoJson: null,
    interactive: true
  };
  const tiles = new Map();
  let activePointerId = null;
  let dragging = false;
  let moved = false;
  let committedCamera = null;
  let localCameraSeq = 0;
  let appliedExtSeq = 0;
  let lastPreviewAt = 0;
  let sentPreview = false;
  const PREVIEW_THROTTLE_MS = 80;
  let startX = 0;
  let startY = 0;
  let lastX = 0;
  let lastY = 0;

  function emit(name, data) {
    if (window.ipc && typeof window.ipc.postMessage === 'function') {
      window.ipc.postMessage(JSON.stringify({ name: name, data: data }));
    } else if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.nshMap) {
      window.webkit.messageHandlers.nshMap.postMessage({ name: name, data: data });
    } else if (window.chrome && window.chrome.webview) {
      window.chrome.webview.postMessage({ name: name, data: data });
    }
  }

  function wrapLng(lng) {
    if (lng >= -180 && lng < 180) return lng === 0 ? 0 : lng;
    const w = ((lng + 180) % 360 + 360) % 360 - 180;
    return w >= 180 ? -180 : w;
  }
  function clampLat(lat) { return Math.max(-MAX_LAT, Math.min(MAX_LAT, lat)); }
  function clampZoom(z) { return Math.max(0, Math.min(22, Number.isFinite(z) ? z : 2)); }
  function toNorm(pos) {
    const lng = wrapLng(pos.lng);
    const lat = clampLat(pos.lat);
    const nx = Math.min(1 - Number.EPSILON / 2, Math.max(0, (lng + 180) / 360));
    const s = Math.sin(lat * Math.PI / 180);
    return [nx, 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)];
  }
  function worldWidthPx() {
    return TILE * Math.pow(2, clampZoom(state.camera.zoom));
  }
  function toScreen(pos) {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    const world = worldWidthPx();
    const [px, py] = toNorm(pos);
    const [cx, cy] = toNorm(state.camera.center);
    let dx = px - cx;
    if (dx > 0.5) dx -= 1; else if (dx < -0.5) dx += 1;
    return [w * 0.5 + dx * world, h * 0.5 + (py - cy) * world];
  }
  function toLngLat(sx, sy) {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    const world = worldWidthPx();
    const [cx, cy] = toNorm(state.camera.center);
    const nx = ((cx + (sx - w * 0.5) / world) % 1 + 1) % 1;
    const ny = Math.max(0, Math.min(1, cy + (sy - h * 0.5) / world));
    const n = Math.PI - 2 * Math.PI * ny;
    const lat = Math.atan(Math.sinh(n)) * 180 / Math.PI;
    return { lng: wrapLng(nx * 360 - 180), lat: clampLat(lat) };
  }

  function expandUrl(tpl, z, x, y) {
    const subs = ['a', 'b', 'c'];
    return tpl
      .trim()
      .replaceAll('{z}', String(z))
      .replaceAll('{x}', String(x))
      .replaceAll('{y}', String(y))
      .replaceAll('{s}', subs[(x + y) % 3]);
  }

  function releaseTileEntry(entry) {
    if (!entry || !entry.img) return;
    entry.img.onload = null;
    entry.img.onerror = null;
    try { entry.img.src = ''; } catch (_) {}
  }

  function touchTile(url, entry) {
    tiles.delete(url);
    tiles.set(url, entry);
  }

  function evictTiles(visibleUrls) {
    if (tiles.size <= TILE_CACHE_CAPACITY) return;
    for (const [url, entry] of tiles.entries()) {
      if (tiles.size <= TILE_CACHE_CAPACITY) break;
      if (!visibleUrls.has(url)) {
        releaseTileEntry(entry);
        tiles.delete(url);
      }
    }
  }

  function clearAllTiles() {
    for (const entry of tiles.values()) releaseTileEntry(entry);
    tiles.clear();
  }

  function clearFailedTiles() {
    for (const [url, entry] of tiles.entries()) {
      if (entry.failed) {
        releaseTileEntry(entry);
        tiles.delete(url);
      }
    }
  }

  function unwrapPath(points, isPolygonRing) {
    const world = worldWidthPx();
    const pts = [];
    let minX = Infinity, maxX = -Infinity;
    let prevX = null, prevLng = null, prevLat = null;
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const p = toScreen(pt);
      let x = p[0], y = p[1];
      if (prevX !== null && prevLng !== null && prevLat !== null && world > 0) {
        let dlng = pt.lng - prevLng;
        const explicitFullWorld =
          Boolean(isPolygonRing) &&
          (dlng === 360 || dlng === -360) &&
          Math.abs(prevLng) === 180 &&
          Math.abs(pt.lng) === 180 &&
          Math.abs(pt.lat - prevLat) <= 1e-12;
        if (!explicitFullWorld && (dlng > 180 || dlng < -180)) {
          dlng = ((dlng + 180) % 360 + 360) % 360 - 180;
          if (dlng === -180 && pt.lng > prevLng) dlng = 180;
        }
        x = prevX + (dlng / 360) * world;
      }
      prevX = x;
      prevLng = pt.lng;
      prevLat = pt.lat;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      pts.push([x, y]);
    }
    return { pts, minX, maxX, world };
  }

  function periodicShifts(minX, maxX, world, w) {
    if (!(world > 0) || !Number.isFinite(minX) || !Number.isFinite(maxX)) return [0];
    const kMin = Math.ceil((-maxX) / world);
    const kMax = Math.floor((w - minX) / world);
    if (!Number.isFinite(kMin) || !Number.isFinite(kMax) || kMin > kMax) return [];
    const count = kMax - kMin + 1;
    if (!Number.isFinite(count) || count > MAX_PERIODIC_COPIES) return [];
    const shifts = [];
    for (let k = kMin; k <= kMax; k++) shifts.push(k * world);
    return shifts;
  }

  function parseGeoPosRaw(val) {
    if (!Array.isArray(val) || val.length < 2) return null;
    const raw = [];
    for (let i = 0; i < val.length; i++) {
      const coord = val[i];
      if (typeof coord !== 'number' || !Number.isFinite(coord)) return null;
      raw.push(coord);
    }
    return { pos: { lng: raw[0], lat: raw[1] }, raw };
  }

  function parseGeoPos(val) {
    const parsed = parseGeoPosRaw(val);
    return parsed ? parsed.pos : null;
  }

  function parseGeoPosList(val, minLen) {
    if (!Array.isArray(val) || val.length < minLen) return null;
    const out = [];
    for (let i = 0; i < val.length; i++) {
      const pos = parseGeoPos(val[i]);
      if (!pos) return null;
      out.push(pos);
    }
    return out;
  }

  function rawPositionsEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  function parseGeoPolygonRings(val) {
    if (!Array.isArray(val) || val.length === 0) return null;
    const out = [];
    for (let i = 0; i < val.length; i++) {
      const arr = val[i];
      if (!Array.isArray(arr) || arr.length < 4) return null;
      const ring = [];
      let firstRaw = null, lastRaw = null;
      for (let j = 0; j < arr.length; j++) {
        const parsed = parseGeoPosRaw(arr[j]);
        if (!parsed) return null;
        if (j === 0) firstRaw = parsed.raw;
        lastRaw = parsed.raw;
        ring.push(parsed.pos);
      }
      if (!rawPositionsEqual(firstRaw, lastRaw)) return null;
      out.push(ring);
    }
    return out;
  }

  function parseGeoGeometry(val) {
    if (!val || typeof val !== 'object' || typeof val.type !== 'string') return null;
    if (val.type === 'GeometryCollection') {
      if (!Array.isArray(val.geometries)) return null;
      const geometries = [];
      for (let i = 0; i < val.geometries.length; i++) {
        const g = parseGeoGeometry(val.geometries[i]);
        if (!g) return null;
        geometries.push(g);
      }
      return { type: 'GeometryCollection', geometries };
    }
    const c = val.coordinates;
    if (val.type === 'Point') {
      const pos = parseGeoPos(c);
      return pos ? { type: 'Point', pos } : null;
    }
    if (val.type === 'MultiPoint') {
      const pts = parseGeoPosList(c, 0);
      return pts ? { type: 'MultiPoint', pts } : null;
    }
    if (val.type === 'LineString') {
      const pts = parseGeoPosList(c, 2);
      return pts ? { type: 'LineString', pts } : null;
    }
    if (val.type === 'MultiLineString') {
      if (!Array.isArray(c)) return null;
      const lines = [];
      for (let i = 0; i < c.length; i++) {
        const line = parseGeoPosList(c[i], 2);
        if (!line) return null;
        lines.push(line);
      }
      return { type: 'MultiLineString', lines };
    }
    if (val.type === 'Polygon') {
      const rings = parseGeoPolygonRings(c);
      return rings ? { type: 'Polygon', rings } : null;
    }
    if (val.type === 'MultiPolygon') {
      if (!Array.isArray(c)) return null;
      const polys = [];
      for (let i = 0; i < c.length; i++) {
        const rings = parseGeoPolygonRings(c[i]);
        if (!rings) return null;
        polys.push(rings);
      }
      return { type: 'MultiPolygon', polys };
    }
    return null;
  }

  function defaultGeoStyle() {
    return {
      stroke: '#2563eb',
      strokeWidth: 2.5,
      fill: '#3b82f6',
      fillOpacity: 96 / 255,
      pointRadius: 6
    };
  }

  function stripColorAlpha(color) {
    const trimmed = color.trim();
    const lower = trimmed.toLowerCase();
    if (lower === 'transparent') return 'rgb(0, 0, 0)';
    if (trimmed[0] === '#') {
      if (trimmed.length === 5) return trimmed.slice(0, 4);
      if (trimmed.length === 9) return trimmed.slice(0, 7);
      return trimmed;
    }
    const fnMatch = /^([a-z]+)\(([^)]*)\)$/i.exec(trimmed);
    if (fnMatch) {
      const fn = fnMatch[1].toLowerCase();
      const body = fnMatch[2].trim();
      const slashIdx = body.indexOf('/');
      if (slashIdx !== -1) {
        const base = body.slice(0, slashIdx).trim();
        const baseFn = fn === 'rgba' ? 'rgb' : (fn === 'hsla' ? 'hsl' : fn);
        return baseFn + '(' + base + ')';
      }
      if (fn === 'rgb' || fn === 'rgba' || fn === 'hsl' || fn === 'hsla') {
        const parts = body.split(',');
        if (parts.length === 4) {
          const baseFn = (fn === 'rgb' || fn === 'rgba') ? 'rgb' : 'hsl';
          return baseFn + '(' + parts.slice(0, 3).map((p) => p.trim()).join(', ') + ')';
        }
      }
      return trimmed;
    }
    if (ctx && typeof ctx.save === 'function') {
      ctx.save();
      ctx.fillStyle = '#000000';
      ctx.fillStyle = trimmed;
      const resolved = ctx.fillStyle;
      ctx.restore();
      if (typeof resolved === 'string' && /^rgba\(/i.test(resolved)) {
        const parts = resolved.slice(5, -1).split(',');
        if (parts.length === 4) {
          return 'rgb(' + parts.slice(0, 3).map((p) => p.trim()).join(', ') + ')';
        }
      }
    }
    return trimmed;
  }

  function parseGeoFeature(val) {
    if (!val || typeof val !== 'object' || val.type !== 'Feature') return null;
    if (!Object.prototype.hasOwnProperty.call(val, 'geometry')) return null;
    const props = val.properties;
    if (props !== undefined && props !== null && (typeof props !== 'object' || Array.isArray(props))) {
      return null;
    }
    const geometry = val.geometry === null ? null : parseGeoGeometry(val.geometry);
    if (val.geometry !== null && !geometry) return null;
    const style = defaultGeoStyle();
    if (props && typeof props === 'object') {
      if (typeof props.stroke === 'string') style.stroke = props.stroke;
      if (typeof props['stroke-width'] === 'number') {
        const sw = Math.fround(props['stroke-width']);
        if (!Number.isFinite(props['stroke-width']) || !Number.isFinite(sw) || sw <= 0 || sw > MAX_STROKE_WIDTH_PX) {
          return null;
        }
        style.strokeWidth = sw;
      }
      const fillVal = typeof props.fill === 'string'
        ? props.fill
        : (typeof props['marker-color'] === 'string' ? props['marker-color'] : null);
      if (fillVal !== null) {
        style.fill = fillVal;
        style.fillOpacity = null;
      }
      if (typeof props['fill-opacity'] === 'number' && Number.isFinite(props['fill-opacity'])) {
        style.fillOpacity = Math.max(0, Math.min(1, props['fill-opacity']));
      }
      if (typeof props['point-radius'] === 'number') {
        const pr = Math.fround(props['point-radius']);
        if (!Number.isFinite(props['point-radius']) || !Number.isFinite(pr) || pr <= 0 || pr > MAX_POINT_RADIUS_PX) {
          return null;
        }
        style.pointRadius = pr;
      }
    }
    return { geometry, style };
  }

  function parseGeoJson(raw) {
    if (!raw) return null;
    let obj = raw;
    if (typeof raw === 'string') {
      try { obj = JSON.parse(raw); } catch (_) { return null; }
    }
    if (!obj || typeof obj !== 'object' || typeof obj.type !== 'string') return null;
    if (obj.type === 'FeatureCollection') {
      if (!Array.isArray(obj.features)) return null;
      const features = [];
      for (let i = 0; i < obj.features.length; i++) {
        const f = parseGeoFeature(obj.features[i]);
        if (!f) return null;
        features.push(f);
      }
      return features;
    }
    if (obj.type === 'Feature') {
      const f = parseGeoFeature(obj);
      return f ? [f] : null;
    }
    const geom = parseGeoGeometry(obj);
    return geom ? [{ geometry: geom, style: defaultGeoStyle() }] : null;
  }

  function drawPolyline(points, color, width, w) {
    if (!points || points.length < 2) return;
    if (width !== undefined && width !== null) {
      if (typeof width !== 'number' || !Number.isFinite(width) || width <= 0 || width > MAX_STROKE_WIDTH_PX) {
        return;
      }
    }
    const strokeW = Math.max(0.5, typeof width === 'number' ? width : 3);
    const pad = strokeW * 0.5;
    const { pts, minX, maxX, world } = unwrapPath(points, false);
    const shifts = periodicShifts(minX - pad, maxX + pad, world, w);
    ctx.strokeStyle = color || '#2563eb';
    ctx.lineWidth = strokeW;
    for (let s = 0; s < shifts.length; s++) {
      const shiftX = shifts[s];
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const x = pts[i][0] + shiftX, y = pts[i][1];
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  function drawGeoPoint(pos, style, w) {
    const [sx, sy] = toScreen(pos);
    const world = worldWidthPx();
    const pad = style.pointRadius + 2.5;
    const shifts = periodicShifts(sx - pad, sx + pad, world, w);
    for (let s = 0; s < shifts.length; s++) {
      const px = sx + shifts[s];
      if (style.fillOpacity !== 0) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(px, sy, style.pointRadius, 0, Math.PI * 2);
        if (style.fillOpacity !== null) {
          ctx.globalAlpha = style.fillOpacity;
          ctx.fillStyle = stripColorAlpha(style.fill);
        } else {
          ctx.fillStyle = style.fill;
        }
        ctx.fill();
        ctx.restore();
      }
      ctx.beginPath();
      ctx.arc(px, sy, style.pointRadius, 0, Math.PI * 2);
      ctx.strokeStyle = style.stroke;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  function drawGeoPolygon(rings, style, w) {
    if (!rings || rings.length === 0) return;
    const world = worldWidthPx();
    const screenRings = [];
    let minX = Infinity, maxX = -Infinity;
    let outerCenterX = null;
    for (let i = 0; i < rings.length; i++) {
      const unwrapped = unwrapPath(rings[i], true);
      let rminX = unwrapped.minX, rmaxX = unwrapped.maxX;
      const pts = unwrapped.pts;
      if (i === 0) {
        if (Number.isFinite(rminX) && Number.isFinite(rmaxX)) {
          outerCenterX = (rminX + rmaxX) * 0.5;
        }
      } else if (outerCenterX !== null && world > 0 && Number.isFinite(rminX) && Number.isFinite(rmaxX)) {
        const innerCenterX = (rminX + rmaxX) * 0.5;
        const alignShift = Math.round((outerCenterX - innerCenterX) / world) * world;
        if (alignShift !== 0) {
          for (let j = 0; j < pts.length; j++) pts[j][0] += alignShift;
          rminX += alignShift;
          rmaxX += alignShift;
        }
      }
      if (rminX < minX) minX = rminX;
      if (rmaxX > maxX) maxX = rmaxX;
      screenRings.push(pts);
    }
    const pad = Math.max(0.5, style.strokeWidth * 0.5);
    const shifts = periodicShifts(minX - pad, maxX + pad, world, w);
    for (let s = 0; s < shifts.length; s++) {
      const shiftX = shifts[s];
      ctx.beginPath();
      for (let r = 0; r < screenRings.length; r++) {
        const pts = screenRings[r];
        if (pts.length < 2) continue;
        for (let i = 0; i < pts.length; i++) {
          const x = pts[i][0] + shiftX, y = pts[i][1];
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.closePath();
      }
      if (style.fillOpacity !== 0) {
        ctx.save();
        if (style.fillOpacity !== null) {
          ctx.globalAlpha = style.fillOpacity;
          ctx.fillStyle = stripColorAlpha(style.fill);
        } else {
          ctx.fillStyle = style.fill;
        }
        ctx.fill('evenodd');
        ctx.restore();
      }
      if (style.stroke && style.stroke !== 'transparent') {
        ctx.strokeStyle = style.stroke;
        ctx.lineWidth = style.strokeWidth;
        ctx.stroke();
      }
    }
  }

  function drawGeoGeometry(geom, style, w) {
    if (!geom) return;
    if (geom.type === 'Point') {
      drawGeoPoint(geom.pos, style, w);
    } else if (geom.type === 'MultiPoint') {
      for (let i = 0; i < geom.pts.length; i++) drawGeoPoint(geom.pts[i], style, w);
    } else if (geom.type === 'LineString') {
      drawPolyline(geom.pts, style.stroke, style.strokeWidth, w);
    } else if (geom.type === 'MultiLineString') {
      for (let i = 0; i < geom.lines.length; i++) drawPolyline(geom.lines[i], style.stroke, style.strokeWidth, w);
    } else if (geom.type === 'Polygon') {
      drawGeoPolygon(geom.rings, style, w);
    } else if (geom.type === 'MultiPolygon') {
      for (let i = 0; i < geom.polys.length; i++) drawGeoPolygon(geom.polys[i], style, w);
    } else if (geom.type === 'GeometryCollection') {
      for (let i = 0; i < geom.geometries.length; i++) drawGeoGeometry(geom.geometries[i], style, w);
    }
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#eaf0f6';
    ctx.fillRect(0, 0, w, h);

    const zoom = clampZoom(state.camera.zoom);
    const z = Math.max(0, Math.min(22, Math.floor(zoom)));
    const count = 1 << z;
    const tilePx = TILE * Math.pow(2, zoom - z);
    const world = tilePx * count;
    const [cx, cy] = toNorm(state.camera.center);
    const ox = cx * world - w * 0.5;
    const oy = cy * world - h * 0.5;
    const x0 = Math.floor(ox / tilePx), x1 = Math.ceil((ox + w) / tilePx) - 1;
    const y0 = Math.max(0, Math.floor(oy / tilePx));
    const y1 = Math.min(count - 1, Math.ceil((oy + h) / tilePx) - 1);
    const now = Date.now();

    const visibleUrls = new Set();
    ctx.strokeStyle = '#d0dae4';
    ctx.lineWidth = 1;
    for (let ty = y0; ty <= y1; ty++) {
      for (let tx = x0; tx <= x1; tx++) {
        const wx = ((tx % count) + count) % count;
        const sx = tx * tilePx - ox, sy = ty * tilePx - oy;
        ctx.strokeRect(sx, sy, tilePx, tilePx);
        if (state.tileUrlTemplate) {
          const url = expandUrl(state.tileUrlTemplate, z, wx, ty);
          visibleUrls.add(url);
          if (state.hostManagedTiles) {
            const dataUrl = state.tileData && state.tileData[url];
            if (typeof dataUrl === 'string' && dataUrl.length > 0) {
              let entry = tiles.get(url);
              if (!entry || entry.src !== dataUrl) {
                if (entry) releaseTileEntry(entry);
                const img = new Image();
                entry = { img, src: dataUrl, ready: false, failed: false, failedAt: 0 };
                tiles.set(url, entry);
                img.onload = () => {
                  if (tiles.get(url) !== entry) return;
                  entry.ready = true;
                  entry.failed = false;
                  draw();
                };
                img.onerror = () => {
                  if (tiles.get(url) !== entry) return;
                  entry.ready = false;
                  entry.failed = true;
                  entry.failedAt = Date.now();
                };
                img.src = dataUrl;
              } else {
                touchTile(url, entry);
              }
              if (entry.ready) ctx.drawImage(entry.img, sx, sy, tilePx, tilePx);
            }
          } else {
            let entry = tiles.get(url);
            if (!entry || (entry.failed && (now - entry.failedAt) >= TILE_RETRY_MS)) {
              if (entry) releaseTileEntry(entry);
              const img = new Image();
              entry = { img, src: url, ready: false, failed: false, failedAt: 0 };
              tiles.set(url, entry);
              img.onload = () => {
                if (tiles.get(url) !== entry) return;
                entry.ready = true;
                entry.failed = false;
                draw();
              };
              img.onerror = () => {
                if (tiles.get(url) !== entry) return;
                entry.ready = false;
                entry.failed = true;
                entry.failedAt = Date.now();
                emit('tileError', { url, message: 'failed to load tile' });
              };
              img.src = url;
            } else {
              touchTile(url, entry);
            }
            if (entry.ready) ctx.drawImage(entry.img, sx, sy, tilePx, tilePx);
          }
        }
      }
    }
    evictTiles(visibleUrls);

    if (state.parsedGeoJson) {
      for (let i = 0; i < state.parsedGeoJson.length; i++) {
        const feature = state.parsedGeoJson[i];
        if (feature.geometry) drawGeoGeometry(feature.geometry, feature.style, w);
      }
    }

    for (const line of state.polylines) {
      drawPolyline(line.points, line.color || '#2563eb', line.width !== undefined ? line.width : null, w);
    }

    for (const m of state.markers) {
      const [sx, sy] = toScreen(m.position);
      const size = markerSize(m);
      const scale = size / 18;
      const shifts = periodicShifts(sx - 10 * scale, sx + 10 * scale, world, w);
      for (let s = 0; s < shifts.length; s++) {
        const mx = sx + shifts[s];
        ctx.beginPath(); ctx.arc(mx, sy, 9 * scale, 0, Math.PI * 2); ctx.fillStyle = '#ffffff'; ctx.fill();
        ctx.beginPath(); ctx.arc(mx, sy, 7 * scale, 0, Math.PI * 2); ctx.fillStyle = m.color || '#ef4444'; ctx.fill();
        ctx.beginPath(); ctx.arc(mx, sy, 2.5 * scale, 0, Math.PI * 2); ctx.fillStyle = '#ffffff'; ctx.fill();
      }
    }
  }

  function cloneCamera(cam) {
    return {
      center: { lng: cam.center.lng, lat: cam.center.lat },
      zoom: cam.zoom,
      bearing: cam.bearing !== undefined ? cam.bearing : null,
      pitch: cam.pitch !== undefined ? cam.pitch : null
    };
  }

  function emitRegionChange() {
    localCameraSeq += 1;
    sentPreview = false;
    lastPreviewAt = 0;
    const payload = cloneCamera(state.camera);
    payload._nshSeq = localCameraSeq;
    payload._nshExtSeq = appliedExtSeq;
    emit('regionChange', payload);
  }

  function emitPreviewCamera(force) {
    const now = Date.now();
    if (!force && (now - lastPreviewAt) < PREVIEW_THROTTLE_MS) return;
    lastPreviewAt = now;
    sentPreview = true;
    const payload = cloneCamera(state.camera);
    payload._nshExtSeq = appliedExtSeq;
    emit('previewCamera', payload);
  }

  function clearPreviewCamera() {
    if (!sentPreview) return;
    sentPreview = false;
    lastPreviewAt = 0;
    emit('previewCamera', { clear: true, _nshExtSeq: appliedExtSeq });
  }

  function resetGesture(restoreCamera) {
    const shouldRestore = Boolean(restoreCamera && moved && committedCamera);
    const saved = committedCamera;
    if (activePointerId !== null && canvas.releasePointerCapture) {
      try { canvas.releasePointerCapture(activePointerId); } catch (_) {}
    }
    activePointerId = null;
    dragging = false;
    moved = false;
    committedCamera = null;
    if (shouldRestore) {
      state.camera = saved;
      draw();
      clearPreviewCamera();
    } else if (!restoreCamera) {
      sentPreview = false;
      lastPreviewAt = 0;
    }
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (!state.interactive || activePointerId !== null) return;
    if (e.pointerType === 'mouse' && typeof e.button === 'number' && e.button !== 0) return;
    activePointerId = e.pointerId;
    dragging = true;
    moved = false;
    committedCamera = cloneCamera(state.camera);
    startX = e.clientX;
    startY = e.clientY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    }
  });
  window.addEventListener('pointermove', (e) => {
    if (!dragging || !state.interactive || e.pointerId !== activePointerId) return;
    if (!moved) {
      if (Math.hypot(e.clientX - startX, e.clientY - startY) <= DRAG_THRESHOLD_PX) return;
      moved = true;
    }
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    const world = worldWidthPx();
    const [cx, cy] = toNorm(state.camera.center);
    const nx = ((cx - dx / world) % 1 + 1) % 1;
    const ny = Math.max(0, Math.min(1, cy - dy / world));
    const n = Math.PI - 2 * Math.PI * ny;
    state.camera.center = { lng: wrapLng(nx * 360 - 180), lat: clampLat(Math.atan(Math.sinh(n)) * 180 / Math.PI) };
    clearFailedTiles();
    draw();
    emitPreviewCamera(!sentPreview);
  });
  window.addEventListener('pointercancel', (e) => {
    if (!dragging || e.pointerId !== activePointerId) return;
    resetGesture(true);
  });
  canvas.addEventListener('lostpointercapture', (e) => {
    if (!dragging || e.pointerId !== activePointerId) return;
    resetGesture(true);
  });
  window.addEventListener('pointerup', (e) => {
    if (!dragging || e.pointerId !== activePointerId) return;
    const wasMoved = moved;
    resetGesture(false);
    if (!state.interactive) return;
    if (wasMoved) {
      emitRegionChange();
    } else {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left, y = e.clientY - rect.top;
      const world = worldWidthPx();
      const vpW = canvas.clientWidth || 1;
      let bestMarker = null;
      let bestDist = Infinity;
      for (const m of state.markers) {
        const [mx0, my] = toScreen(m.position);
        const shift = world > 0 ? Math.round((x - mx0) / world) * world : 0;
        const mx = mx0 + shift;
        const hitRadius = Math.max(MARKER_HIT_RADIUS_PX, markerSize(m) / 2 + 5);
        if (mx < -hitRadius || mx > vpW + hitRadius) continue;
        const dist = Math.hypot(mx - x, my - y);
        if (dist <= hitRadius && dist < bestDist) {
          bestMarker = m;
          bestDist = dist;
        }
      }
      if (bestMarker) {
        emit('markerPress', { id: bestMarker.id, position: bestMarker.position });
        return;
      }
      emit('mapPress', { position: toLngLat(x, y) });
    }
  });
  canvas.addEventListener('wheel', (e) => {
    if (!state.interactive) return;
    e.preventDefault();
    if (dragging) resetGesture(true);
    state.camera.zoom = clampZoom(state.camera.zoom - e.deltaY / 240);
    clearFailedTiles();
    draw();
    emitRegionChange();
  }, { passive: false });
  window.addEventListener('resize', draw);

  window.__nshMap = {
    setProp(name, value) {
      if (name === 'camera' && value) {
        const ackSeq = typeof value._nshAckSeq === 'number' ? value._nshAckSeq : null;
        const extSeq = typeof value._nshExtSeq === 'number' ? value._nshExtSeq : null;
        if (ackSeq === null) {
          if (extSeq === null || extSeq >= appliedExtSeq) {
            if (extSeq !== null) appliedExtSeq = extSeq;
            resetGesture(false);
            state.camera = cloneCamera(value);
            clearFailedTiles();
          }
        } else if (extSeq !== null && extSeq > appliedExtSeq) {
          appliedExtSeq = extSeq;
          resetGesture(false);
          state.camera = cloneCamera(value);
          clearFailedTiles();
        } else if ((extSeq === null || extSeq === appliedExtSeq) && ackSeq <= localCameraSeq) {
          if (!dragging && ackSeq === localCameraSeq) {
            state.camera = cloneCamera(value);
            clearFailedTiles();
          }
        } else if (extSeq === null || extSeq === appliedExtSeq) {
          resetGesture(false);
          state.camera = cloneCamera(value);
          clearFailedTiles();
        }
      } else if (name === 'tileUrlTemplate') {
        const nextTpl = typeof value === 'string' && value.trim().length > 0 ? value.trim() : null;
        if (nextTpl !== state.tileUrlTemplate) {
          if (!nextTpl) clearAllTiles();
          else clearFailedTiles();
          state.tileUrlTemplate = nextTpl;
        }
      } else if (name === 'hostManagedTiles') {
        state.hostManagedTiles = value === true;
      } else if (name === 'tileData') {
        state.tileData = value && typeof value === 'object' ? value : Object.create(null);
      } else if (name === 'markers') {
        state.markers = Array.isArray(value) ? value : [];
      } else if (name === 'polylines') {
        state.polylines = Array.isArray(value) ? value : [];
      } else if (name === 'geojson') {
        state.geojson = value || null;
        state.parsedGeoJson = parseGeoJson(state.geojson);
      } else if (name === 'interactive') {
        state.interactive = value !== false;
        if (!state.interactive) resetGesture(true);
      }
      draw();
    },
    command(name, args) {
      if (name === 'flyTo' && args) {
        resetGesture(false);
        state.camera = cloneCamera(args);
        clearFailedTiles();
        draw();
        emitRegionChange();
      } else if (name === 'setZoom' && typeof args === 'number') {
        resetGesture(false);
        state.camera.zoom = clampZoom(args);
        clearFailedTiles();
        draw();
        emitRegionChange();
      }
    }
  };
  draw();
})();
</script>
</body>
</html>
"#
}

/// Parses a bridge message JSON object `{ "name": "...", "data": ... }` emitted by native adapters.
pub fn parse_bridge_message(raw: &str) -> Option<(String, serde_json::Value)> {
    #[derive(Deserialize)]
    struct Msg {
        name: String,
        data: serde_json::Value,
    }
    serde_json::from_str::<Msg>(raw)
        .ok()
        .map(|msg| (msg.name, msg.data))
}

/// Formats a `window.__nshMap.setProp(...)` JavaScript call for a prop update.
pub fn format_set_prop_js(name: &str, value: Option<&serde_json::Value>) -> String {
    let key = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_owned());
    let val = value
        .and_then(|v| serde_json::to_string(v).ok())
        .unwrap_or_else(|| "null".to_owned());
    format!("if (window.__nshMap) window.__nshMap.setProp({key}, {val});")
}

/// Ordered pending WebView bridge operation queued before initial page load completes.
#[derive(Clone, Debug, PartialEq)]
pub enum PendingBridgeOp {
    /// Property update (`window.__nshMap.setProp(name, value)`).
    SetProp(String, Option<serde_json::Value>),
    /// Imperative command (`window.__nshMap.command(name, args)`).
    Command(String, serde_json::Value),
}

/// Ordered queue of pre-load prop updates and commands that coalesces repeated updates to
/// the same property since the last command without reordering across command boundaries.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PendingBridgeQueue {
    ops: Vec<PendingBridgeOp>,
    last_command_idx: usize,
}

impl PendingBridgeQueue {
    /// Queues a property update, coalescing with an existing update for `name` only after the last command.
    pub fn push_prop(&mut self, name: &str, value: Option<serde_json::Value>) {
        for op in &mut self.ops[self.last_command_idx..] {
            if let PendingBridgeOp::SetProp(existing, slot) = op
                && existing == name
            {
                *slot = value;
                return;
            }
        }
        self.ops.push(PendingBridgeOp::SetProp(name.to_owned(), value));
    }

    /// Queues an imperative command in arrival order, establishing a coalescing barrier.
    pub fn push_command(&mut self, name: &str, args: serde_json::Value) {
        self.ops.push(PendingBridgeOp::Command(name.to_owned(), args));
        self.last_command_idx = self.ops.len();
    }

    /// Drains all queued operations in arrival order as JavaScript statements ready to evaluate.
    pub fn drain_scripts(&mut self) -> Vec<String> {
        self.last_command_idx = 0;
        self.ops
            .drain(..)
            .map(|op| match op {
                PendingBridgeOp::SetProp(name, value) => format_set_prop_js(&name, value.as_ref()),
                PendingBridgeOp::Command(name, args) => format_command_js(&name, &args),
            })
            .collect()
    }

    /// Returns the number of queued operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` when no operations are queued.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Clears all queued operations.
    pub fn clear(&mut self) {
        self.ops.clear();
        self.last_command_idx = 0;
    }
}

/// Formats a `window.__nshMap.command(...)` JavaScript call.
pub fn format_command_js(name: &str, args: &serde_json::Value) -> String {
    let cmd = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_owned());
    let val = serde_json::to_string(args).unwrap_or_else(|_| "null".to_owned());
    format!("if (window.__nshMap) window.__nshMap.command({cmd}, {val});")
}

/// Helper for adapters checking a [`LngLat`] round-trip serialization.
pub fn _marker_count(markers: &[MapMarker], polylines: &[MapPolyline], center: LngLat) -> usize {
    let _ = center;
    markers.len() + polylines.len()
}
