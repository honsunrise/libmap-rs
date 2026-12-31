//! NSH `MapView` component, imperative `MapViewApi` methods, and `NativeView` wrapper.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use nsh_core::JsonValue;
use nsh_core::access::{Access, TrustedPaths};
#[cfg(not(target_arch = "wasm32"))]
use nsh_core::element::blocking;
use nsh_core::element::{
    Accessible, AnyElement, Bounds, ElNode, Element, Event, HttpResponse, ImageSrc, Interactive, IntoElement,
    IntoReactive, NativeEvent, NativeView, PanEvent, ParentElement, Points, PressEvent, Prop, Props, Quotas,
    Reactive, RefuseConnections, Scope, Signal, Spawned, Styled, System, WheelEvent,
    access as ambient_access, cleanup, component, data_dir as ambient_data_dir, dynamic, effect,
    engine_context, fetch as ambient_fetch, image, methods, native, signal, spawn, timer as ambient_timer,
    view,
};
use nsh_core::image::AssetBase;
use serde::Deserialize;
use tokio::sync::{Semaphore, mpsc};

use crate::compositor::{
    DEFAULT_BACKGROUND_RGBA, DEFAULT_GRID_RGBA, composite_map_rgba_isolated, hit_test_markers,
};
use crate::geojson::GeoJsonDocument;
use crate::projection::{
    MAPKIT_MAX_ZOOM, MAX_ZOOM, clamp_lat, clamp_zoom, lng_lat_to_screen, pan_center, screen_to_lng_lat,
    visible_tiles, wrap_lng,
};
use crate::tiles::{
    AuthorizedTileTarget, DecodedTile, MAX_TILE_BYTES, TileCache, authorize_component_tile,
    decode_tile_bytes, expand_tile_url, read_bounded_file, read_contained_asset_from_dirs,
};
use crate::types::{
    LngLat, MapCamera, MapMarker, MapPolyline, MapRenderMode, ScreenPoint, TileCoord, ViewportSize,
    parse_css_color, validate_stroke_width,
};

/// Native component identifier registered by `crates/{linux,apple,windows,gpui}` adapters.
pub const COMPONENT_NAME: &str = "nsh-map.mapview";
/// Native component identifier for the Apple MapKit host (`crates/apple` `mapkit.rs`).
pub const MAPKIT_COMPONENT_NAME: &str = "nsh-map.mapkit";
/// Native event emitted when the camera region changes.
pub const REGION_CHANGE_EVENT: &str = "regionChange";
/// Native event emitted when a marker is pressed.
pub const MARKER_PRESS_EVENT: &str = "markerPress";
/// Native event emitted when the map background is pressed.
pub const MAP_PRESS_EVENT: &str = "mapPress";
/// Native event emitted when a tile fails to load.
pub const TILE_ERROR_EVENT: &str = "tileError";
/// Internal native bridge event carrying a throttled preview camera during interactive pan.
const PREVIEW_CAMERA_EVENT: &str = "previewCamera";

const DEFAULT_VIEWPORT_WIDTH: u32 = 512;
const DEFAULT_VIEWPORT_HEIGHT: u32 = 384;
const DEFAULT_TILE_CACHE_CAPACITY: usize = 64;
const MAX_CONCURRENT_TILE_FETCHES: usize = 8;
const MARKER_HIT_RADIUS_PX: f64 = 14.0;
const DEFAULT_COMPONENT_TILE_TIMEOUT: Duration = Duration::from_secs(15);

/// Props for the [`MapView`] component.
#[derive(Clone, Debug, PartialEq, Props)]
pub struct MapViewProps {
    /// Initial and controlled geographic center of the map camera.
    pub center: Prop<LngLat>,
    /// Initial and controlled Web Mercator zoom level (`0.0..=22.0`).
    pub zoom: Prop<f64>,
    /// Optional slippy-map tile URL template containing `{z}`, `{x}`, `{y}`, and optional `{s}`.
    pub tile_url_template: Prop<Option<String>>,
    /// Marker overlays rendered on top of tiles and GeoJSON layers.
    #[prop(default)]
    pub markers: Prop<Vec<MapMarker>>,
    /// Polyline overlays rendered on top of tiles and GeoJSON layers.
    #[prop(default)]
    pub polylines: Prop<Vec<MapPolyline>>,
    /// Optional GeoJSON document string (`FeatureCollection`, `Feature`, or bare Geometry).
    pub geojson: Prop<Option<String>>,
    /// Whether pointer press, pan, and wheel zoom interactions are enabled.
    #[prop(default = true)]
    pub interactive: Prop<bool>,
    /// Selects pure-Rust raster compositing (`"raster"`, default) or host `NativeView` (`"native"`).
    #[prop(default)]
    pub mode: Prop<MapRenderMode>,
    /// Optional explicit raster width in pixels when layout bounds are not yet measured.
    pub render_width: Prop<Option<u32>>,
    /// Optional explicit raster height in pixels when layout bounds are not yet measured.
    pub render_height: Prop<Option<u32>>,
}

/// Events emitted by [`MapView`].
#[derive(Clone, Debug, PartialEq, Event)]
pub enum MapViewEvent {
    /// Emitted when user interaction or `flyTo` / `setZoom` moves the camera.
    RegionChange {
        /// Updated camera position and zoom.
        camera: MapCamera,
    },
    /// Emitted when the user presses a marker.
    MarkerPress {
        /// Identifier of the pressed marker.
        id: String,
        /// Geographic position of the pressed marker.
        position: LngLat,
    },
    /// Emitted when the user presses the map outside any marker.
    MapPress {
        /// Geographic coordinate under the press location.
        position: LngLat,
    },
    /// Emitted when fetching or decoding a tile fails.
    TileError {
        /// Resolved tile URL that failed.
        url: String,
        /// Diagnostic message.
        message: String,
    },
}

/// Imperative ref API for [`MapView`].
#[derive(Clone)]
pub struct MapViewApi {
    camera: Signal<MapCamera>,
    preview_camera: Signal<Option<MapCamera>>,
    camera_ack: Rc<Cell<Option<u64>>>,
    camera_sync_rev: Signal<u64>,
    viewport: Signal<ViewportSize>,
    max_zoom: Rc<Cell<f64>>,
    scope: Scope<MapViewEvent>,
}

#[methods]
impl MapViewApi {
    /// Maximum zoom level the active map host accepts (`MAPKIT_MAX_ZOOM` in `mode="mapkit"`).
    pub fn max_zoom(&self) -> f64 {
        self.max_zoom.get()
    }

    /// Moves the map camera to `camera` and emits `RegionChange`.
    pub fn fly_to(&self, camera: MapCamera) {
        let normalized = clamp_camera_to_host(camera, self.max_zoom.get());
        self.camera_ack.set(None);
        if self.preview_camera.get_untracked().is_some() {
            self.preview_camera.set(None);
        }
        self.camera.set(normalized);
        self.camera_sync_rev.update(|rev| *rev = rev.wrapping_add(1));
        self.scope.emit(MapViewEvent::RegionChange { camera: normalized });
    }

    /// Updates the camera zoom level and emits `RegionChange`.
    pub fn set_zoom(&self, zoom: f64) {
        let mut cam = self.camera.get_untracked();
        if zoom.is_finite() {
            cam.zoom = zoom.clamp(0.0, self.max_zoom.get());
        }
        self.camera_ack.set(None);
        if self.preview_camera.get_untracked().is_some() {
            self.preview_camera.set(None);
        }
        self.camera.set(cam);
        self.camera_sync_rev.update(|rev| *rev = rev.wrapping_add(1));
        self.scope.emit(MapViewEvent::RegionChange { camera: cam });
    }

    /// Projects a viewport-local point `(x, y)` in logical points to WGS 84 `(lng, lat)`.
    pub fn screen_to_lng_lat(&self, x: f64, y: f64) -> LngLat {
        let cam = self.camera.get_untracked();
        let vp = self.viewport.get_untracked();
        screen_to_lng_lat(ScreenPoint::new(x, y), cam.center, cam.zoom, vp).unwrap_or(cam.center)
    }

    /// Projects a WGS 84 coordinate to viewport-local screen points.
    pub fn lng_lat_to_screen(&self, pos: LngLat) -> ScreenPoint {
        let cam = self.camera.get_untracked();
        let vp = self.viewport.get_untracked();
        lng_lat_to_screen(pos, cam.center, cam.zoom, vp).unwrap_or_default()
    }
}

fn host_max_zoom(mode: MapRenderMode) -> f64 {
    if mode == MapRenderMode::MapKit {
        MAPKIT_MAX_ZOOM
    } else {
        MAX_ZOOM
    }
}

fn clamp_camera_to_host(camera: MapCamera, max_zoom: f64) -> MapCamera {
    let mut normalized = normalize_camera(camera);
    if normalized.zoom > max_zoom {
        normalized.zoom = max_zoom;
    }
    normalized
}

fn normalize_camera(camera: MapCamera) -> MapCamera {
    let lng = wrap_lng(camera.center.lng).unwrap_or(0.0);
    let lat = clamp_lat(camera.center.lat).unwrap_or(0.0);
    let zoom = clamp_zoom(camera.zoom).unwrap_or(2.0);
    MapCamera {
        center: LngLat::new(lng, lat),
        zoom,
        bearing: camera.bearing.filter(|v| v.is_finite()),
        pitch: camera.pitch.filter(|v| v.is_finite()),
    }
}

struct TileFetchRequest {
    url: String,
    generation: u64,
    target: AuthorizedTileTarget,
}

struct TileFetchResult {
    url: String,
    generation: u64,
    outcome: Result<(DecodedTile, Vec<u8>), String>,
}

struct InflightEntry {
    generation: u64,
    task: Option<Spawned<()>>,
}

struct HostTilePipeline {
    cache: Rc<RefCell<TileCache>>,
    tile_revision: Signal<u64>,
}

fn viewport_json(viewport: ViewportSize) -> JsonValue {
    let mut map = serde_json::Map::new();
    map.insert("width".to_owned(), JsonValue::from(f64::from(viewport.width)));
    map.insert("height".to_owned(), JsonValue::from(f64::from(viewport.height)));
    JsonValue::Object(map)
}

fn serialize_camera_with_ack(camera: MapCamera, ack_seq: Option<u64>, ext_rev: u64) -> JsonValue {
    let mut val = serde_json::to_value(camera).unwrap_or(JsonValue::Null);
    if let JsonValue::Object(map) = &mut val {
        map.insert("_nshExtSeq".to_owned(), JsonValue::from(ext_rev));
        if let Some(seq) = ack_seq {
            map.insert("_nshAckSeq".to_owned(), JsonValue::from(seq));
        }
    }
    val
}

async fn fetch_with_timeout(url: &str, timeout: Duration) -> Result<HttpResponse, String> {
    let mut fetch_fut = std::pin::pin!(ambient_fetch(url));
    let mut timer_fut = std::pin::pin!(ambient_timer(timeout));
    std::future::poll_fn(|cx| {
        if let Poll::Ready(res) = fetch_fut.as_mut().poll(cx) {
            return Poll::Ready(res);
        }
        if timer_fut.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(format!(
                "tile request timed out after {} ms for {url}",
                timeout.as_millis()
            )));
        }
        Poll::Pending
    })
    .await
}

fn build_tile_data_json(
    cache: &mut TileCache,
    template: Option<String>,
    cam: MapCamera,
    vp: ViewportSize,
) -> JsonValue {
    let Some(tpl) = template else {
        return JsonValue::Object(serde_json::Map::new());
    };
    let mut map = serde_json::Map::new();
    if let Ok(placements) = visible_tiles(cam.center, cam.zoom, vp) {
        for placement in placements {
            if let Ok(url) = expand_tile_url(&tpl, placement.coord)
                && !map.contains_key(&url)
                && let Some(data_url) = cache.get_data_url(&url)
            {
                map.insert(url, JsonValue::String(data_url.to_string()));
            }
        }
    }
    JsonValue::Object(map)
}

fn setup_host_tile_pipeline(
    camera: Signal<MapCamera>,
    preview_camera: Signal<Option<MapCamera>>,
    viewport: Signal<ViewportSize>,
    alive: Rc<Cell<bool>>,
    read_template: impl Fn() -> Option<String> + 'static,
    on_error: impl Fn(String, String) + 'static,
) -> HostTilePipeline {
    let tile_revision = signal(0u64);
    let cache = Rc::new(RefCell::new(TileCache::new(DEFAULT_TILE_CACHE_CAPACITY, None)));
    let inflight: Rc<RefCell<HashMap<String, InflightEntry>>> = Rc::new(RefCell::new(HashMap::new()));
    let next_generation = Rc::new(Cell::new(0u64));
    let current_visible = Rc::new(RefCell::new(HashSet::<String>::new()));
    let fetch_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_TILE_FETCHES));
    let (tx, mut rx) = mpsc::unbounded_channel::<TileFetchResult>();
    let (req_tx, mut req_rx) = mpsc::unbounded_channel::<TileFetchRequest>();
    let on_error: Rc<dyn Fn(String, String)> = Rc::new(on_error);

    {
        let alive = Rc::clone(&alive);
        let inflight = Rc::clone(&inflight);
        let current_visible = Rc::clone(&current_visible);
        cleanup(move || {
            alive.set(false);
            current_visible.borrow_mut().clear();
            let mut map = inflight.borrow_mut();
            for (_, entry) in map.drain() {
                if let Some(task) = entry.task {
                    task.cancel();
                }
            }
        });
    }

    // Engine-thread receiver integrating completed background tile fetches into the reactive tree.
    {
        let cache = Rc::clone(&cache);
        let inflight = Rc::clone(&inflight);
        let current_visible = Rc::clone(&current_visible);
        let alive = Rc::clone(&alive);
        let on_error = Rc::clone(&on_error);
        spawn(async move {
            while let Some(first) = rx.recv().await {
                if !alive.get() {
                    break;
                }
                let mut changed = false;
                let mut pending = vec![first];
                while let Ok(more) = rx.try_recv() {
                    pending.push(more);
                }
                for msg in pending {
                    if !alive.get() {
                        break;
                    }
                    let is_current = {
                        let mut map = inflight.borrow_mut();
                        if map.get(&msg.url).is_some_and(|e| e.generation == msg.generation) {
                            map.remove(&msg.url);
                            true
                        } else {
                            false
                        }
                    };
                    if !is_current {
                        continue;
                    }
                    match msg.outcome {
                        Ok((tile, encoded)) => {
                            let insert_result =
                                cache
                                    .borrow_mut()
                                    .try_insert(msg.url.clone(), tile, Some(&encoded));
                            match insert_result {
                                Ok(()) => changed = true,
                                Err(err) => {
                                    let still_visible = current_visible.borrow().contains(&msg.url);
                                    if still_visible && alive.get() {
                                        on_error(msg.url, err.to_string());
                                    }
                                },
                            }
                        },
                        Err(message) => {
                            let still_visible = current_visible.borrow().contains(&msg.url);
                            if still_visible && alive.get() {
                                on_error(msg.url, message);
                            }
                        },
                    }
                }
                if changed
                    && alive.get()
                    && let Some(rev) = tile_revision.try_get()
                {
                    tile_revision.try_set(rev.wrapping_add(1));
                }
            }
        });
    }

    // Component-owned bounded fetcher dispatching host-authorized HTTP, asset, and file tile reads.
    {
        let tx = tx.clone();
        let inflight = Rc::clone(&inflight);
        let current_visible = Rc::clone(&current_visible);
        let fetch_semaphore = Arc::clone(&fetch_semaphore);
        spawn(async move {
            while let Some(req) = req_rx.recv().await {
                let still_active = inflight
                    .borrow()
                    .get(&req.url)
                    .is_some_and(|e| e.generation == req.generation);
                if !still_active {
                    continue;
                }
                let url_key = req.url.clone();
                let generation = req.generation;
                let tx = tx.clone();
                let inflight_task = Rc::clone(&inflight);
                let current_visible = Rc::clone(&current_visible);
                let semaphore = Arc::clone(&fetch_semaphore);
                let handle = spawn(async move {
                    let Ok(_permit) = semaphore.acquire_owned().await else {
                        let mut map = inflight_task.borrow_mut();
                        if map.get(&req.url).is_some_and(|e| e.generation == generation) {
                            map.remove(&req.url);
                        }
                        return;
                    };
                    if !current_visible.borrow().contains(&req.url) {
                        let mut map = inflight_task.borrow_mut();
                        if map.get(&req.url).is_some_and(|e| e.generation == generation) {
                            map.remove(&req.url);
                        }
                        return;
                    }
                    let url = req.url;
                    let outcome = match req.target {
                        AuthorizedTileTarget::LocalFile(resolved_path) => {
                            read_and_decode_file_async(url.clone(), resolved_path).await
                        },
                        AuthorizedTileTarget::ContainedAsset { dirs, rel } => {
                            read_and_decode_contained_asset_async(url.clone(), dirs, rel).await
                        },
                        AuthorizedTileTarget::Http(fetch_url)
                        | AuthorizedTileTarget::OpaqueAsset(fetch_url) => {
                            match fetch_with_timeout(fetch_url.as_str(), DEFAULT_COMPONENT_TILE_TIMEOUT).await
                            {
                                Ok(resp) if resp.ok() => decode_tile_async(url.clone(), resp.body).await,
                                Ok(resp) => Err(format!(
                                    "tile request failed for {url}: HTTP status {}",
                                    resp.status()
                                )),
                                Err(err) => Err(err),
                            }
                        },
                    };
                    let _ = tx.send(TileFetchResult {
                        url,
                        generation,
                        outcome,
                    });
                });
                let mut map = inflight.borrow_mut();
                if let Some(entry) = map.get_mut(&url_key)
                    && entry.generation == generation
                {
                    entry.task = Some(handle);
                } else {
                    handle.cancel();
                }
            }
        });
    }

    // Trigger host-authorized asynchronous fetches for missing visible tiles.
    {
        let cache = Rc::clone(&cache);
        let inflight = Rc::clone(&inflight);
        let next_generation = Rc::clone(&next_generation);
        let current_visible = Rc::clone(&current_visible);
        let last_invalid_template: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
        let req_tx = req_tx.clone();
        let alive = Rc::clone(&alive);
        let on_error = Rc::clone(&on_error);
        effect(move || {
            if !alive.get() {
                return;
            }
            let cancel_offscreen = |keep: &HashSet<String>| {
                let mut map = inflight.borrow_mut();
                let stale_keys: Vec<String> =
                    map.keys().filter(|url| !keep.contains(*url)).cloned().collect();
                for key in stale_keys {
                    if let Some(entry) = map.remove(&key)
                        && let Some(task) = entry.task
                    {
                        task.cancel();
                    }
                }
            };

            let Some(template) = normalize_template(read_template()) else {
                *last_invalid_template.borrow_mut() = None;
                let empty = HashSet::new();
                cancel_offscreen(&empty);
                current_visible.borrow_mut().clear();
                cache.borrow_mut().set_pinned(empty);
                return;
            };
            if let Err(err) = expand_tile_url(&template, TileCoord { z: 0, x: 0, y: 0 }) {
                let empty = HashSet::new();
                cancel_offscreen(&empty);
                current_visible.borrow_mut().clear();
                cache.borrow_mut().set_pinned(empty);
                let should_emit = last_invalid_template.borrow().as_deref() != Some(template.as_str());
                if should_emit {
                    *last_invalid_template.borrow_mut() = Some(template.clone());
                    on_error(template, err.to_string());
                }
                return;
            }
            *last_invalid_template.borrow_mut() = None;

            let cam = preview_camera.get().unwrap_or_else(|| camera.get());
            let vp = viewport.get();
            let Ok(placements) = visible_tiles(cam.center, cam.zoom, vp) else {
                let empty = HashSet::new();
                cancel_offscreen(&empty);
                current_visible.borrow_mut().clear();
                cache.borrow_mut().set_pinned(empty);
                return;
            };

            let mut visible_urls = HashSet::with_capacity(placements.len());
            let mut ordered_urls = Vec::with_capacity(placements.len());
            for placement in &placements {
                if let Ok(url) = expand_tile_url(&template, placement.coord)
                    && visible_urls.insert(url.clone())
                {
                    ordered_urls.push(url);
                }
            }
            cancel_offscreen(&visible_urls);
            *current_visible.borrow_mut() = visible_urls.clone();
            cache.borrow_mut().set_pinned(visible_urls);

            let sys = build_component_system();

            for url in ordered_urls {
                if !alive.get() {
                    return;
                }
                if cache.borrow_mut().get(&url).is_some() {
                    continue;
                }
                if inflight.borrow().contains_key(&url) {
                    continue;
                }
                let target = match authorize_component_tile(&url, &sys) {
                    Ok(target) => target,
                    Err(err) => {
                        on_error(url, err.to_string());
                        if !alive.get() {
                            return;
                        }
                        continue;
                    },
                };
                let generation = next_generation.get().wrapping_add(1);
                next_generation.set(generation);
                inflight.borrow_mut().insert(
                    url.clone(),
                    InflightEntry {
                        generation,
                        task: None,
                    },
                );
                if req_tx
                    .send(TileFetchRequest {
                        url: url.clone(),
                        generation,
                        target,
                    })
                    .is_err()
                {
                    inflight.borrow_mut().remove(&url);
                }
            }
        });
    }

    HostTilePipeline { cache, tile_revision }
}

fn normalize_template(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    })
}

fn filter_markers(markers: Vec<MapMarker>) -> (Vec<MapMarker>, Vec<(String, String)>) {
    let mut valid = Vec::with_capacity(markers.len());
    let mut errors = Vec::new();
    for marker in markers {
        if !marker.position.lng.is_finite() || !marker.position.lat.is_finite() {
            errors.push((
                format!("marker:{}", marker.id),
                format!(
                    "marker `{}` has non-finite coordinates ({}, {})",
                    marker.id, marker.position.lng, marker.position.lat
                ),
            ));
            continue;
        }
        if let Some(color) = marker.color.as_deref()
            && let Err(err) = parse_css_color(color)
        {
            errors.push((format!("marker:{}", marker.id), err.to_string()));
            continue;
        }
        valid.push(marker);
    }
    (valid, errors)
}

fn filter_polylines(polylines: Vec<MapPolyline>) -> (Vec<MapPolyline>, Vec<(String, String)>) {
    let mut valid = Vec::with_capacity(polylines.len());
    let mut errors = Vec::new();
    for polyline in polylines {
        if let Some(bad_pt) = polyline
            .points
            .iter()
            .find(|pt| !pt.lng.is_finite() || !pt.lat.is_finite())
        {
            errors.push((
                format!("polyline:{}", polyline.id),
                format!(
                    "polyline `{}` has non-finite vertex ({}, {})",
                    polyline.id, bad_pt.lng, bad_pt.lat
                ),
            ));
            continue;
        }
        if let Some(width) = polyline.width
            && let Err(err) = validate_stroke_width(width)
        {
            errors.push((format!("polyline:{}", polyline.id), err.to_string()));
            continue;
        }
        if let Some(color) = polyline.color.as_deref()
            && let Err(err) = parse_css_color(color)
        {
            errors.push((format!("polyline:{}", polyline.id), err.to_string()));
            continue;
        }
        valid.push(polyline);
    }
    (valid, errors)
}

async fn decode_tile_async(url: String, bytes: Vec<u8>) -> Result<(DecodedTile, Vec<u8>), String> {
    if bytes.len() > MAX_TILE_BYTES {
        return Err(format!("tile payload exceeds {MAX_TILE_BYTES} byte limit"));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let url_decode = url.clone();
        match blocking(move || {
            decode_tile_bytes(&url_decode, &bytes)
                .map(|tile| (tile, bytes))
                .map_err(|err| err.to_string())
        })
        .await
        {
            Ok(res) => res,
            Err(err) => Err(format!("tile decode task failed for {url}: {err}")),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        decode_tile_bytes(&url, &bytes)
            .map(|tile| (tile, bytes))
            .map_err(|err| err.to_string())
    }
}

async fn read_and_decode_file_async(
    url: String,
    resolved_path: PathBuf,
) -> Result<(DecodedTile, Vec<u8>), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let url_decode = url.clone();
        match blocking(move || {
            read_bounded_file(&resolved_path, &url_decode)
                .and_then(|bytes| decode_tile_bytes(&url_decode, &bytes).map(|tile| (tile, bytes)))
                .map_err(|err| err.to_string())
        })
        .await
        {
            Ok(res) => res,
            Err(err) => Err(format!("file tile task failed for {url}: {err}")),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = resolved_path;
        read_bounded_file(std::path::Path::new(""), &url)
            .map(|_| unreachable!())
            .map_err(|err| err.to_string())
    }
}

async fn read_and_decode_contained_asset_async(
    url: String,
    dirs: Vec<PathBuf>,
    rel: String,
) -> Result<(DecodedTile, Vec<u8>), String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let url_decode = url.clone();
        match blocking(move || {
            read_contained_asset_from_dirs(&dirs, &rel, &url_decode)
                .and_then(|bytes| decode_tile_bytes(&url_decode, &bytes).map(|tile| (tile, bytes)))
                .map_err(|err| err.to_string())
        })
        .await
        {
            Ok(res) => res,
            Err(err) => Err(format!("asset tile task failed for {url}: {err}")),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        read_contained_asset_from_dirs(&dirs, &rel, &url)
            .map(|_| unreachable!())
            .map_err(|err| err.to_string())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn existing_dir(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|p| p.is_dir())
}

fn build_component_system() -> System {
    let access = ambient_access().unwrap_or_else(|| Arc::new(Access::all()));
    let data_dir = ambient_data_dir().or_else(nsh_core::data_dir);
    #[cfg(not(target_arch = "wasm32"))]
    let paths = {
        let mut paths = engine_context::<TrustedPaths>()
            .map(|p| (*p).clone())
            .unwrap_or_default();
        if paths.cache_dir.is_none() {
            paths.cache_dir = existing_dir(nsh_core::cache_dir());
        }
        if paths.home_dir.is_none() {
            paths.home_dir = ["HOME", "USERPROFILE"]
                .into_iter()
                .filter_map(std::env::var_os)
                .map(PathBuf::from)
                .find_map(|p| existing_dir(Some(p)));
        }
        if paths.plugin_dir.is_none() {
            paths.plugin_dir = std::env::var_os("NSH_DEV_APP_DIR")
                .map(PathBuf::from)
                .and_then(|p| existing_dir(Some(p)));
        }
        paths
    };
    #[cfg(target_arch = "wasm32")]
    let paths = engine_context::<TrustedPaths>()
        .map(|p| (*p).clone())
        .unwrap_or_default();
    let refuse = engine_context::<RefuseConnections>().map(|r| (*r).clone());
    let asset_base = engine_context::<AssetBase>().map(|b| (*b).clone());
    System::new(access, data_dir, paths, Quotas::default())
        .with_refuse_connections(refuse)
        .with_asset_base(asset_base)
}

/// Interactive tile, GeoJSON, marker, and polyline map component.
#[component(methods = MapViewApi)]
pub fn MapView(props: MapViewProps, cx: Scope<MapViewEvent>) -> impl IntoElement {
    let max_zoom: Rc<Cell<f64>> = Rc::new(Cell::new(host_max_zoom(props.mode.get_untracked())));
    let initial_cam = clamp_camera_to_host(
        MapCamera {
            center: props.center.get_untracked(),
            zoom: props.zoom.get_untracked(),
            bearing: None,
            pitch: None,
        },
        max_zoom.get(),
    );
    let default_vp = ViewportSize {
        width: DEFAULT_VIEWPORT_WIDTH,
        height: DEFAULT_VIEWPORT_HEIGHT,
    };
    let initial_vp = ViewportSize::new(
        props
            .render_width
            .get_untracked()
            .filter(|w| *w > 0)
            .unwrap_or(DEFAULT_VIEWPORT_WIDTH),
        props
            .render_height
            .get_untracked()
            .filter(|h| *h > 0)
            .unwrap_or(DEFAULT_VIEWPORT_HEIGHT),
    )
    .unwrap_or(default_vp);

    let camera = signal(initial_cam);
    let preview_camera = signal(None::<MapCamera>);
    let camera_ack: Rc<Cell<Option<u64>>> = Rc::new(Cell::new(None));
    let camera_sync_rev = signal(0u64);
    let measured_viewport = signal(None::<ViewportSize>);
    let viewport = signal(initial_vp);

    let pipeline = {
        let template_prop = props.tile_url_template;
        let mode_prop = props.mode;
        let alive = Rc::new(Cell::new(true));
        setup_host_tile_pipeline(
            camera,
            preview_camera,
            viewport,
            alive,
            move || {
                let _mode = mode_prop.get();
                template_prop.get()
            },
            move |url, message| {
                cx.emit(MapViewEvent::TileError { url, message });
            },
        )
    };
    let cache = pipeline.cache;
    let tile_revision = pipeline.tile_revision;

    cx.methods(MapViewApi {
        camera,
        preview_camera,
        camera_ack: Rc::clone(&camera_ack),
        camera_sync_rev,
        viewport,
        max_zoom: Rc::clone(&max_zoom),
        scope: cx,
    });

    {
        let max_zoom = Rc::clone(&max_zoom);
        let mode_prop = props.mode;
        effect(move || {
            max_zoom.set(host_max_zoom(mode_prop.get()));
        });
    }

    // Keep camera synchronized when external `center` / `zoom` props change,
    // merging only the field(s) whose prop value actually changed.
    {
        let prop_center = props.center;
        let prop_zoom = props.zoom;
        let camera_ack = Rc::clone(&camera_ack);
        let last_prop_center = Cell::new(initial_cam.center);
        let last_prop_zoom = Cell::new(initial_cam.zoom);
        effect(move || {
            let raw_center = prop_center.get();
            let raw_zoom = prop_zoom.get();
            let next_center = LngLat::new(
                wrap_lng(raw_center.lng).unwrap_or(0.0),
                clamp_lat(raw_center.lat).unwrap_or(0.0),
            );
            let next_zoom = clamp_zoom(raw_zoom).unwrap_or(2.0);
            let center_changed = last_prop_center.get() != next_center;
            let zoom_changed = last_prop_zoom.get() != next_zoom;
            if !center_changed && !zoom_changed {
                return;
            }
            last_prop_center.set(next_center);
            last_prop_zoom.set(next_zoom);
            let mut next = camera.get_untracked();
            if center_changed {
                next.center = next_center;
            }
            if zoom_changed {
                next.zoom = next_zoom;
            }
            if camera.get_untracked() != next {
                camera_ack.set(None);
                if preview_camera.get_untracked().is_some() {
                    preview_camera.set(None);
                }
                camera.set(next);
                camera_sync_rev.update(|rev| *rev = rev.wrapping_add(1));
            }
        });
    }

    // Clear any in-flight native drag preview camera when leaving Native mode so
    // Raster tile fetching always follows the committed camera.
    {
        let mode_prop = props.mode;
        effect(move || {
            if mode_prop.get() != MapRenderMode::Native && preview_camera.get_untracked().is_some() {
                preview_camera.set(None);
            }
        });
    }

    // Keep viewport synchronized with preset `render_width` / `render_height` only before layout measurement.
    {
        let rw = props.render_width;
        let rh = props.render_height;
        effect(move || {
            let preset_w = rw.get();
            let preset_h = rh.get();
            if measured_viewport.get_untracked().is_some() {
                return;
            }
            if let (Some(w), Some(h)) = (preset_w, preset_h)
                && let Ok(next) = ViewportSize::new(w, h)
                && viewport.get_untracked() != next
            {
                viewport.set(next);
            }
        });
    }

    // Render reactive raster `image(...)` or host-registered `native(...)` based on `mode`.
    let mode_prop = props.mode;
    let template_prop = props.tile_url_template;
    let markers_prop = props.markers;
    let polylines_prop = props.polylines;
    let geojson_prop = props.geojson;
    let interactive_prop = props.interactive;

    let (initial_markers, _) = filter_markers(markers_prop.get_untracked());
    let (initial_polylines, _) = filter_polylines(polylines_prop.get_untracked());
    let validated_markers: Rc<RefCell<Vec<MapMarker>>> = Rc::new(RefCell::new(initial_markers));
    let validated_polylines: Rc<RefCell<Vec<MapPolyline>>> = Rc::new(RefCell::new(initial_polylines));
    let overlay_rev = signal(0u64);
    {
        let validated_markers = Rc::clone(&validated_markers);
        let validated_polylines = Rc::clone(&validated_polylines);
        effect(move || {
            let (ok_markers, marker_errs) = filter_markers(markers_prop.get());
            for (url, message) in marker_errs {
                cx.emit(MapViewEvent::TileError { url, message });
            }
            let (ok_polylines, polyline_errs) = filter_polylines(polylines_prop.get());
            for (url, message) in polyline_errs {
                cx.emit(MapViewEvent::TileError { url, message });
            }
            let markers_changed = *validated_markers.borrow() != ok_markers;
            let polylines_changed = *validated_polylines.borrow() != ok_polylines;
            if markers_changed {
                *validated_markers.borrow_mut() = ok_markers;
            }
            if polylines_changed {
                *validated_polylines.borrow_mut() = ok_polylines;
            }
            if markers_changed || polylines_changed {
                overlay_rev.update(|rev| *rev = rev.wrapping_add(1));
            }
        });
    }

    let (initial_geojson_doc, initial_geojson_raw) = match geojson_prop.get_untracked() {
        None => (None, None),
        Some(raw) => match GeoJsonDocument::parse(&raw) {
            Ok(doc) => (Some(doc), Some(raw)),
            Err(_) => (None, None),
        },
    };
    let parsed_geojson_state: Rc<RefCell<Option<GeoJsonDocument>>> =
        Rc::new(RefCell::new(initial_geojson_doc));
    let validated_geojson_raw: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(initial_geojson_raw));
    let geojson_rev = signal(0u64);
    {
        let parsed_geojson_state = Rc::clone(&parsed_geojson_state);
        let validated_geojson_raw = Rc::clone(&validated_geojson_raw);
        effect(move || {
            let (next_doc, next_raw) = match geojson_prop.get() {
                None => (None, None),
                Some(raw) => match GeoJsonDocument::parse(&raw) {
                    Ok(doc) => (Some(doc), Some(raw)),
                    Err(err) => {
                        cx.emit(MapViewEvent::TileError {
                            url: "geojson".to_owned(),
                            message: err.to_string(),
                        });
                        (None, None)
                    },
                },
            };
            let raw_changed = *validated_geojson_raw.borrow() != next_raw;
            let doc_changed = *parsed_geojson_state.borrow() != next_doc;
            if doc_changed {
                *parsed_geojson_state.borrow_mut() = next_doc;
            }
            if raw_changed {
                *validated_geojson_raw.borrow_mut() = next_raw;
            }
            if doc_changed || raw_changed {
                geojson_rev.update(|rev| *rev = rev.wrapping_add(1));
            }
        });
    }

    let native_cache = Rc::clone(&cache);
    let native_markers = Rc::clone(&validated_markers);
    let native_polylines = Rc::clone(&validated_polylines);
    let native_geojson_raw = Rc::clone(&validated_geojson_raw);
    let native_camera_ack = Rc::clone(&camera_ack);
    let native_event_ack = Rc::clone(&camera_ack);
    let native_component_name = if mode_prop.get_untracked() == MapRenderMode::MapKit {
        MAPKIT_COMPONENT_NAME
    } else {
        COMPONENT_NAME
    };
    let native_el = native(native_component_name)
        .size_full()
        .label("Interactive Map")
        .prop("hostManagedTiles", JsonValue::Bool(true))
        .prop("camera", move || {
            let ext_rev = camera_sync_rev.get();
            serialize_camera_with_ack(camera.get(), native_camera_ack.get(), ext_rev)
        })
        .prop("tileUrlTemplate", move || match normalize_template(template_prop.get()) {
            Some(url) => JsonValue::String(url),
            None => JsonValue::Null,
        })
        .prop("tileData", move || {
            if mode_prop.get() != MapRenderMode::Native {
                return JsonValue::Null;
            }
            let _rev = tile_revision.get();
            let effective_cam = preview_camera.get().unwrap_or_else(|| camera.get());
            build_tile_data_json(
                &mut native_cache.borrow_mut(),
                normalize_template(template_prop.get()),
                effective_cam,
                viewport.get(),
            )
        })
        .prop("markers", move || {
            let _rev = overlay_rev.get();
            serde_json::to_value(&*native_markers.borrow()).unwrap_or(JsonValue::Null)
        })
        .prop("polylines", move || {
            let _rev = overlay_rev.get();
            serde_json::to_value(&*native_polylines.borrow()).unwrap_or(JsonValue::Null)
        })
        .prop("geojson", move || {
            let _rev = geojson_rev.get();
            match native_geojson_raw.borrow().as_deref() {
                Some(raw) => JsonValue::String(raw.to_owned()),
                None => JsonValue::Null,
            }
        })
        .prop("interactive", move || JsonValue::Bool(interactive_prop.get()))
        .prop("viewport", move || viewport_json(viewport.get()))
        .on_native_event(move |event: &NativeEvent| {
            decode_native_event(event, camera, preview_camera, &native_event_ack, camera_sync_rev, cx);
        });

    let raster_cache = Rc::clone(&cache);
    let raster_geojson = Rc::clone(&parsed_geojson_state);
    let raster_markers = Rc::clone(&validated_markers);
    let raster_polylines = Rc::clone(&validated_polylines);
    let press_markers = Rc::clone(&validated_markers);
    let reported_raster_overlay_errors: Rc<RefCell<HashSet<(String, String)>>> =
        Rc::new(RefCell::new(HashSet::new()));
    let raster_img = image(move || {
        let _rev = tile_revision.get();
        let _gj_rev = geojson_rev.get();
        let _ov_rev = overlay_rev.get();
        let cam = camera.get();
        let vp = viewport.get();
        let template = normalize_template(template_prop.get());

        let mut tile_pairs = Vec::new();
        if let Some(tpl) = template
            && let Ok(placements) = visible_tiles(cam.center, cam.zoom, vp)
        {
            let mut cache_ref = raster_cache.borrow_mut();
            for placement in placements {
                if let Ok(url) = expand_tile_url(&tpl, placement.coord)
                    && let Some(tile) = cache_ref.get(&url)
                {
                    tile_pairs.push((placement, tile));
                }
            }
        }

        let composite_res = {
            let markers = raster_markers.borrow();
            let polylines = raster_polylines.borrow();
            let geojson_doc = raster_geojson.borrow();
            composite_map_rgba_isolated(
                vp,
                cam,
                &tile_pairs,
                geojson_doc.as_ref(),
                &polylines,
                &markers,
                DEFAULT_BACKGROUND_RGBA,
                DEFAULT_GRID_RGBA,
            )
        };

        match composite_res {
            Ok((rgba, overlay_errs)) => {
                let to_emit = {
                    let mut prev = reported_raster_overlay_errors.borrow_mut();
                    let mut current = HashSet::with_capacity(overlay_errs.len());
                    let mut pending_emit = Vec::new();
                    for (url, message) in overlay_errs {
                        let key = (url.clone(), message.clone());
                        if current.insert(key.clone()) && !prev.contains(&key) {
                            pending_emit.push((url, message));
                        }
                    }
                    *prev = current;
                    pending_emit
                };
                for (url, message) in to_emit {
                    cx.emit(MapViewEvent::TileError { url, message });
                }
                ImageSrc::rgba(vp.width, vp.height, rgba)
            },
            Err(_) => ImageSrc::rgba(1, 1, DEFAULT_BACKGROUND_RGBA.to_vec()),
        }
    })
    .size_full();

    let static_raster_el = raster_img.clone().label("Interactive Map");

    let interactive_raster_el = view()
        .size_full()
        .label("Interactive Map")
        .on_press(move |event: &PressEvent| {
            let cam = camera.get_untracked();
            let vp = viewport.get_untracked();
            let pt = ScreenPoint::from(event.position);
            let hit = {
                let markers = press_markers.borrow();
                hit_test_markers(pt, &markers, cam, vp, MARKER_HIT_RADIUS_PX)
                    .ok()
                    .flatten()
                    .map(|marker| (marker.id.clone(), marker.position))
            };
            if let Some((id, position)) = hit {
                cx.emit(MapViewEvent::MarkerPress { id, position });
                return;
            }
            if let Ok(position) = screen_to_lng_lat(pt, cam.center, cam.zoom, vp) {
                cx.emit(MapViewEvent::MapPress { position });
            }
        })
        .on_wheel(move |event: &WheelEvent| {
            let delta_pts = event.delta.points(nsh_core::element::px(16.0));
            let zoom_delta = -f64::from(delta_pts.y.0) / 120.0;
            if !zoom_delta.is_finite() || zoom_delta.abs() <= f64::EPSILON {
                return;
            }
            let mut cam = camera.get_untracked();
            cam.zoom = (cam.zoom + zoom_delta).clamp(0.0, 22.0);
            if preview_camera.get_untracked().is_some() {
                preview_camera.set(None);
            }
            camera.set(cam);
            cx.emit(MapViewEvent::RegionChange { camera: cam });
        })
        .on_pan_end(move |event: &PanEvent| {
            if event.cancelled {
                return;
            }
            let mut cam = camera.get_untracked();
            if let Ok(next_center) = pan_center(
                cam.center,
                cam.zoom,
                f64::from(event.translation.x.0),
                f64::from(event.translation.y.0),
            ) {
                cam.center = next_center;
                if preview_camera.get_untracked().is_some() {
                    preview_camera.set(None);
                }
                camera.set(cam);
                cx.emit(MapViewEvent::RegionChange { camera: cam });
            }
        })
        .child(raster_img);

    view()
        .size_full()
        .relative()
        .overflow_hidden()
        .on_layout(move |bounds: &Bounds<Points>| {
            let w = bounds.size.width.0.round() as u32;
            let h = bounds.size.height.0.round() as u32;
            if let Ok(next) = ViewportSize::new(w, h) {
                measured_viewport.set(Some(next));
                if viewport.get_untracked() != next {
                    viewport.set(next);
                }
            }
        })
        .child(dynamic(move || {
            if matches!(mode_prop.get(), MapRenderMode::Native | MapRenderMode::MapKit) {
                native_el.clone().into_element()
            } else if interactive_prop.get() {
                interactive_raster_el.clone().into_element()
            } else {
                static_raster_el.clone().into_element()
            }
        }))
}

fn decode_native_event(
    event: &NativeEvent,
    camera: Signal<MapCamera>,
    preview_camera: Signal<Option<MapCamera>>,
    camera_ack: &Cell<Option<u64>>,
    camera_sync_rev: Signal<u64>,
    cx: Scope<MapViewEvent>,
) {
    match event.name.as_ref() {
        PREVIEW_CAMERA_EVENT => {
            let event_ext_seq = event.data.get("_nshExtSeq").and_then(JsonValue::as_u64);
            let current_ext_seq = camera_sync_rev.get_untracked();
            if let Some(ev_ext) = event_ext_seq
                && ev_ext < current_ext_seq
            {
                return;
            }
            if event.data.get("clear").and_then(JsonValue::as_bool) == Some(true) {
                if preview_camera.get_untracked().is_some() {
                    preview_camera.set(None);
                }
                return;
            }
            if let Ok(next_camera) = MapCamera::deserialize(&event.data) {
                let normalized = normalize_camera(next_camera);
                if preview_camera.get_untracked() != Some(normalized) {
                    preview_camera.set(Some(normalized));
                }
            }
        },
        REGION_CHANGE_EVENT => {
            if let Ok(next_camera) = MapCamera::deserialize(&event.data) {
                let event_ext_seq = event.data.get("_nshExtSeq").and_then(JsonValue::as_u64);
                let current_ext_seq = camera_sync_rev.get_untracked();
                if let Some(ev_ext) = event_ext_seq
                    && ev_ext < current_ext_seq
                {
                    return;
                }
                let ack_seq = event.data.get("_nshSeq").and_then(JsonValue::as_u64);
                let normalized = normalize_camera(next_camera);
                camera_ack.set(ack_seq);
                if preview_camera.get_untracked().is_some() {
                    preview_camera.set(None);
                }
                if camera.get_untracked() != normalized {
                    camera.set(normalized);
                }
                cx.emit(MapViewEvent::RegionChange { camera: normalized });
            }
        },
        MARKER_PRESS_EVENT => {
            #[derive(Deserialize)]
            struct Payload {
                id: String,
                position: LngLat,
            }
            if let Ok(payload) = Payload::deserialize(&event.data) {
                cx.emit(MapViewEvent::MarkerPress {
                    id: payload.id,
                    position: payload.position,
                });
            }
        },
        MAP_PRESS_EVENT => {
            #[derive(Deserialize)]
            struct Payload {
                position: LngLat,
            }
            if let Ok(payload) = Payload::deserialize(&event.data) {
                cx.emit(MapViewEvent::MapPress {
                    position: payload.position,
                });
            }
        },
        TILE_ERROR_EVENT => {
            #[derive(Deserialize)]
            struct Payload {
                url: String,
                message: String,
            }
            if let Ok(payload) = Payload::deserialize(&event.data) {
                cx.emit(MapViewEvent::TileError {
                    url: payload.url,
                    message: payload.message,
                });
            }
        },
        _ => {},
    }
}

type TileErrorListener = Rc<dyn Fn(&str, &str)>;
type RegionChangeListener = Rc<dyn Fn(&MapCamera)>;

/// Direct Rust builder for the host-registered [`COMPONENT_NAME`] `NativeView` with
/// host-managed tile loading (`http://`, `https://`, `file://`, and `asset:/`).
#[non_exhaustive]
pub struct NativeMapView {
    inner: NativeView,
    camera: Signal<MapCamera>,
    preview_camera: Signal<Option<MapCamera>>,
    camera_ack: Rc<Cell<Option<u64>>>,
    camera_sync_rev: Signal<u64>,
    template: Signal<Option<String>>,
    region_change_listeners: Rc<RefCell<Vec<RegionChangeListener>>>,
    tile_error_listeners: Rc<RefCell<Vec<TileErrorListener>>>,
}

/// Creates a host-backed native map view (`nsh-map.mapview`) reusing host-managed tile loading.
pub fn native_map_view() -> NativeMapView {
    let camera = signal(MapCamera::default());
    let preview_camera = signal(None::<MapCamera>);
    let camera_ack: Rc<Cell<Option<u64>>> = Rc::new(Cell::new(None));
    let camera_sync_rev = signal(0u64);
    let viewport = signal(ViewportSize {
        width: DEFAULT_VIEWPORT_WIDTH,
        height: DEFAULT_VIEWPORT_HEIGHT,
    });
    let template = signal(None::<String>);
    let region_change_listeners: Rc<RefCell<Vec<RegionChangeListener>>> = Rc::new(RefCell::new(Vec::new()));
    let tile_error_listeners: Rc<RefCell<Vec<TileErrorListener>>> = Rc::new(RefCell::new(Vec::new()));

    let alive = Rc::new(Cell::new(true));
    let err_listeners_host = Rc::clone(&tile_error_listeners);
    let alive_host_err = Rc::clone(&alive);
    let pipeline = setup_host_tile_pipeline(
        camera,
        preview_camera,
        viewport,
        Rc::clone(&alive),
        move || template.get(),
        move |url, message| {
            let listeners: Vec<TileErrorListener> = err_listeners_host.borrow().clone();
            for listener in listeners {
                if !alive_host_err.get() {
                    break;
                }
                listener(&url, &message);
            }
        },
    );
    let cache = pipeline.cache;
    let tile_revision = pipeline.tile_revision;

    let prop_camera_ack = Rc::clone(&camera_ack);
    let event_camera_ack = Rc::clone(&camera_ack);
    let region_listeners_native = Rc::clone(&region_change_listeners);
    let err_listeners_native = Rc::clone(&tile_error_listeners);
    let alive_native_events = Rc::clone(&alive);
    let inner = native(COMPONENT_NAME)
        .prop("hostManagedTiles", JsonValue::Bool(true))
        .prop("camera", move || {
            let ext_rev = camera_sync_rev.get();
            serialize_camera_with_ack(camera.get(), prop_camera_ack.get(), ext_rev)
        })
        .prop("tileUrlTemplate", move || match normalize_template(template.get()) {
            Some(url) => JsonValue::String(url),
            None => JsonValue::Null,
        })
        .prop("viewport", move || viewport_json(viewport.get()))
        .prop("tileData", move || {
            let _rev = tile_revision.get();
            let effective_cam = preview_camera.get().unwrap_or_else(|| camera.get());
            build_tile_data_json(
                &mut cache.borrow_mut(),
                normalize_template(template.get()),
                effective_cam,
                viewport.get(),
            )
        })
        .on_layout(move |bounds: &Bounds<Points>| {
            let w = bounds.size.width.0.round() as u32;
            let h = bounds.size.height.0.round() as u32;
            if let Ok(next) = ViewportSize::new(w, h)
                && viewport.get_untracked() != next
            {
                viewport.set(next);
            }
        })
        .on_native_event(move |event: &NativeEvent| {
            if !alive_native_events.get() {
                return;
            }
            match event.name.as_ref() {
                PREVIEW_CAMERA_EVENT => {
                    let event_ext_seq = event.data.get("_nshExtSeq").and_then(JsonValue::as_u64);
                    let current_ext_seq = camera_sync_rev.get_untracked();
                    if let Some(ev_ext) = event_ext_seq
                        && ev_ext < current_ext_seq
                    {
                        return;
                    }
                    if event.data.get("clear").and_then(JsonValue::as_bool) == Some(true) {
                        if preview_camera.get_untracked().is_some() {
                            preview_camera.set(None);
                        }
                        return;
                    }
                    if let Ok(next_camera) = MapCamera::deserialize(&event.data) {
                        let normalized = normalize_camera(next_camera);
                        if preview_camera.get_untracked() != Some(normalized) {
                            preview_camera.set(Some(normalized));
                        }
                    }
                },
                REGION_CHANGE_EVENT => {
                    if let Ok(next_camera) = MapCamera::deserialize(&event.data) {
                        let event_ext_seq = event.data.get("_nshExtSeq").and_then(JsonValue::as_u64);
                        let current_ext_seq = camera_sync_rev.get_untracked();
                        if let Some(ev_ext) = event_ext_seq
                            && ev_ext < current_ext_seq
                        {
                            return;
                        }
                        let ack_seq = event.data.get("_nshSeq").and_then(JsonValue::as_u64);
                        let normalized = normalize_camera(next_camera);
                        event_camera_ack.set(ack_seq);
                        if preview_camera.get_untracked().is_some() {
                            preview_camera.set(None);
                        }
                        if camera.get_untracked() != normalized {
                            camera.set(normalized);
                        }
                        let listeners: Vec<RegionChangeListener> = region_listeners_native.borrow().clone();
                        for listener in listeners {
                            if !alive_native_events.get() {
                                break;
                            }
                            listener(&normalized);
                        }
                    }
                },
                TILE_ERROR_EVENT => {
                    #[derive(Deserialize)]
                    struct Payload {
                        url: String,
                        message: String,
                    }
                    if let Ok(payload) = Payload::deserialize(&event.data) {
                        let listeners: Vec<TileErrorListener> = err_listeners_native.borrow().clone();
                        for listener in listeners {
                            if !alive_native_events.get() {
                                break;
                            }
                            listener(&payload.url, &payload.message);
                        }
                    }
                },
                _ => {},
            }
        });

    NativeMapView {
        inner,
        camera,
        preview_camera,
        camera_ack,
        camera_sync_rev,
        template,
        region_change_listeners,
        tile_error_listeners,
    }
}

impl Default for NativeMapView {
    fn default() -> Self {
        native_map_view()
    }
}

impl NativeMapView {
    /// Binds the map camera property.
    pub fn camera(self, camera: impl IntoReactive<MapCamera>) -> Self {
        match camera.into_reactive() {
            Reactive::Static(cam) => {
                self.camera_ack.set(None);
                if self.preview_camera.get_untracked().is_some() {
                    self.preview_camera.set(None);
                }
                self.camera.set(normalize_camera(cam));
                self.camera_sync_rev.update(|rev| *rev = rev.wrapping_add(1));
            },
            Reactive::Bound(read) => {
                let cam_sig = self.camera;
                let preview_sig = self.preview_camera;
                let cam_ack = Rc::clone(&self.camera_ack);
                let cam_rev = self.camera_sync_rev;
                effect(move || {
                    let next = normalize_camera(read());
                    if cam_sig.get_untracked() != next {
                        cam_ack.set(None);
                        if preview_sig.get_untracked().is_some() {
                            preview_sig.set(None);
                        }
                        cam_sig.set(next);
                        cam_rev.update(|rev| *rev = rev.wrapping_add(1));
                    }
                });
            },
        }
        self
    }

    /// Binds the tile URL template property (supports `http://`, `https://`, `file://`, and `asset:/`).
    pub fn tile_url_template(self, template: impl IntoReactive<String>) -> Self {
        match template.into_reactive() {
            Reactive::Static(tpl) => {
                self.template.set(Some(tpl));
            },
            Reactive::Bound(read) => {
                let tpl_sig = self.template;
                effect(move || {
                    tpl_sig.set(Some(read()));
                });
            },
        }
        self
    }

    /// Subscribes to native `regionChange` events.
    pub fn on_region_change(self, listener: impl Fn(&MapCamera) + 'static) -> Self {
        self.region_change_listeners.borrow_mut().push(Rc::new(listener));
        self
    }

    /// Subscribes to host and native tile loading error events `(url, message)`.
    pub fn on_tile_error(self, listener: impl Fn(&str, &str) + 'static) -> Self {
        self.tile_error_listeners.borrow_mut().push(Rc::new(listener));
        self
    }
}

impl IntoElement for NativeMapView {
    fn into_element(self) -> AnyElement {
        self.inner.into_element()
    }
}

impl Element for NativeMapView {
    fn node(&mut self) -> &mut ElNode {
        self.inner.node()
    }
}
