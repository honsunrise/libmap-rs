//! Interactive Web Mercator tile, GeoJSON, marker, and polyline map library and
//! [`MapView`] component for Native Shell (`nsh`), backed by [`libmap_rs`].

pub mod bridge;
pub mod component;
pub use libmap_rs::{compositor, error, geojson, projection, types};
pub mod tiles;

use std::collections::HashMap;

pub use component::{
    COMPONENT_NAME, MAP_PRESS_EVENT, MARKER_PRESS_EVENT, MapView, MapViewApi, MapViewEvent, MapViewProps,
    NativeMapView, REGION_CHANGE_EVENT, TILE_ERROR_EVENT, map_view, native_map_view,
};
pub use libmap_rs::{
    DEFAULT_BACKGROUND_RGBA, DEFAULT_GRID_RGBA, DEFAULT_MARKER_RGBA, DEFAULT_POLYLINE_RGBA,
    DEFAULT_TILE_CACHE_MAX_BYTES, DecodedTile, GeoJsonDocument, GeoJsonFeature, GeoJsonGeometry,
    GeoJsonStyle, LngLat, MAX_MERCATOR_LAT, MAX_POINT_RADIUS_PX, MAX_STROKE_WIDTH_PX, MAX_VIEWPORT_PIXELS,
    MAX_ZOOM, MIN_ZOOM, MapCamera, MapError, MapMarker, MapPolyline, MapRenderMode, ScreenPoint, TILE_SIZE,
    TileCache, TileCoord, TilePlacement, ViewportSize, clamp_lat, clamp_zoom, composite_map_rgba,
    decode_tile_bytes, expand_tile_url, hit_test_markers, lng_lat_to_norm, lng_lat_to_screen,
    lng_lat_to_tile, norm_to_lng_lat, pan_center, parse_css_color, screen_to_lng_lat, visible_tiles,
    wrap_lng,
};
use nsh_core::element::{JsError, Registry, System, module, native_module};
pub use tiles::{
    authorize_and_resolve_tile, authorize_tile_url, fetch_authorized_tile, fetch_tile_bytes_and_decode,
};

#[native_module("nsh-map")]
fn native(registry: &mut Registry) {
    registry.register::<MapView>();
    registry.module::<Map>();
}

/// Imperative map projection, GeoJSON, and tile-snapshot module exposed to TSX/JS.
#[module]
pub struct Map;

const MAX_SNAPSHOT_DECODED_BYTES: usize = 128 * 1024 * 1024;

#[module]
impl Map {
    /// Projects a WGS 84 coordinate to screen points for the given camera and viewport size.
    pub fn lng_lat_to_screen(
        pos: LngLat,
        camera: MapCamera,
        width: u32,
        height: u32,
    ) -> Result<ScreenPoint, JsError> {
        let viewport = ViewportSize::new(width, height)?;
        Ok(lng_lat_to_screen(pos, camera.center, camera.zoom, viewport)?)
    }

    /// Unprojects screen points `(x, y)` back to WGS 84 coordinates for the given camera and viewport size.
    pub fn screen_to_lng_lat(
        point: ScreenPoint,
        camera: MapCamera,
        width: u32,
        height: u32,
    ) -> Result<LngLat, JsError> {
        let viewport = ViewportSize::new(width, height)?;
        Ok(screen_to_lng_lat(point, camera.center, camera.zoom, viewport)?)
    }

    /// Computes a camera that frames `points` inside a `width` x `height` viewport with
    /// `padding_px` margin on every side.
    pub fn fit_bounds(
        points: Vec<LngLat>,
        width: u32,
        height: u32,
        padding_px: Option<f64>,
    ) -> Result<MapCamera, JsError> {
        let viewport = ViewportSize::new(width, height)?;
        Ok(libmap_rs::fit_bounds(&points, viewport, padding_px.unwrap_or(0.0))?)
    }

    /// Validates a GeoJSON string and returns the total number of parsed geometries.
    pub fn validate_geojson(geojson: String) -> Result<u32, JsError> {
        let doc = GeoJsonDocument::parse(&geojson)?;
        Ok(doc.geometry_count() as u32)
    }

    /// Renders a static straight-RGBA8 map snapshot (fetching tiles when `tile_url_template` is given).
    #[allow(clippy::too_many_arguments)]
    pub fn render_snapshot_rgba(
        camera: MapCamera,
        width: u32,
        height: u32,
        tile_url_template: Option<String>,
        markers: Option<Vec<MapMarker>>,
        polylines: Option<Vec<MapPolyline>>,
        geojson: Option<String>,
        sys: System,
    ) -> Result<Vec<u8>, JsError> {
        let viewport = ViewportSize::new(width, height)?;
        let geojson_doc = geojson.as_deref().map(GeoJsonDocument::parse).transpose()?;

        let mut tile_pairs = Vec::new();
        if let Some(template) = tile_url_template.as_deref() {
            let placements = visible_tiles(camera.center, camera.zoom, viewport)?;
            let mut decoded_by_url: HashMap<String, DecodedTile> = HashMap::new();
            let mut total_decoded_bytes: usize = 0;
            for placement in placements {
                let url = expand_tile_url(template, placement.coord)?;
                if let Some(existing) = decoded_by_url.get(&url) {
                    tile_pairs.push((placement, existing.clone()));
                    continue;
                }
                let (tile, _) = fetch_tile_bytes_and_decode(&url, &sys, 5_000)?;
                total_decoded_bytes = total_decoded_bytes.checked_add(tile.rgba.len()).ok_or_else(|| {
                    MapError::InvalidInput("snapshot decoded tile memory budget overflowed".to_owned())
                })?;
                if total_decoded_bytes > MAX_SNAPSHOT_DECODED_BYTES {
                    return Err(MapError::InvalidInput(format!(
                        "snapshot decoded tile memory ({total_decoded_bytes} bytes) exceeds {MAX_SNAPSHOT_DECODED_BYTES} byte limit"
                    ))
                    .into());
                }
                decoded_by_url.insert(url, tile.clone());
                tile_pairs.push((placement, tile));
            }
        }

        let pixels = composite_map_rgba(
            viewport,
            camera,
            &tile_pairs,
            geojson_doc.as_ref(),
            &polylines.unwrap_or_default(),
            &markers.unwrap_or_default(),
            DEFAULT_BACKGROUND_RGBA,
            DEFAULT_GRID_RGBA,
        )?;
        Ok(pixels)
    }
}
