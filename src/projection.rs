//! Pure-Rust Web Mercator (EPSG:3857) coordinate and slippy-map tile projections.

use std::f64::consts::PI;

use crate::error::MapError;
use crate::types::{LngLat, MapCamera, ScreenPoint, TileCoord, ViewportSize};

/// Maximum representable Web Mercator latitude in degrees (`atan(sinh(pi))`).
pub const MAX_MERCATOR_LAT: f64 = 85.051_128_779_806_59;
/// Standard slippy-map tile size in logical pixels/points.
pub const TILE_SIZE: f64 = 256.0;
/// Minimum supported zoom level.
pub const MIN_ZOOM: f64 = 0.0;
/// Maximum supported zoom level.
pub const MAX_ZOOM: f64 = 22.0;

/// Screen-space placement for a visible tile at integer zoom `coord.z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TilePlacement {
    /// Tile coordinate (with `x` wrapped across the antimeridian).
    pub coord: TileCoord,
    /// Left coordinate in screen points/pixels (may be negative when clipped).
    pub screen_x: f64,
    /// Top coordinate in screen points/pixels (may be negative when clipped).
    pub screen_y: f64,
    /// Rendered tile edge length in screen points/pixels (`256 * 2^(zoom - z)`).
    pub size_px: f64,
}

/// Wraps any finite longitude into `[-180.0, 180.0)`.
pub fn wrap_lng(lng: f64) -> Result<f64, MapError> {
    if !lng.is_finite() {
        return Err(MapError::InvalidInput(format!("longitude must be finite, got {lng}")));
    }
    if (-180.0..180.0).contains(&lng) {
        return Ok(if lng == 0.0 { 0.0 } else { lng });
    }
    let wrapped = (lng + 180.0).rem_euclid(360.0) - 180.0;
    Ok(if wrapped >= 180.0 {
        180.0_f64.next_down()
    } else {
        wrapped
    })
}

/// Clamps any finite latitude into `[-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT]`.
pub fn clamp_lat(lat: f64) -> Result<f64, MapError> {
    if !lat.is_finite() {
        return Err(MapError::InvalidInput(format!("latitude must be finite, got {lat}")));
    }
    Ok(lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT))
}

/// Clamps any finite zoom level into `[MIN_ZOOM, MAX_ZOOM]`.
pub fn clamp_zoom(zoom: f64) -> Result<f64, MapError> {
    if !zoom.is_finite() {
        return Err(MapError::InvalidInput(format!("zoom must be finite, got {zoom}")));
    }
    Ok(zoom.clamp(MIN_ZOOM, MAX_ZOOM))
}

/// Projects `(lng, lat)` into normalized `[0.0, 1.0)` Web Mercator world coordinates.
pub fn lng_lat_to_norm(pos: LngLat) -> Result<(f64, f64), MapError> {
    let lng = wrap_lng(pos.lng)?;
    let lat = clamp_lat(pos.lat)?;
    let nx = ((lng + 180.0) / 360.0).clamp(0.0, 1.0_f64.next_down());
    let sin_lat = lat.to_radians().sin();
    let ny = (0.5 - ((1.0 + sin_lat) / (1.0 - sin_lat)).ln() / (4.0 * PI)).clamp(0.0, 1.0);
    Ok((nx, ny))
}

/// Unprojects normalized `[0.0, 1.0)` Web Mercator world coordinates back to `(lng, lat)`.
pub fn norm_to_lng_lat(nx: f64, ny: f64) -> Result<LngLat, MapError> {
    if !nx.is_finite() || !ny.is_finite() {
        return Err(MapError::InvalidInput(format!(
            "normalized coordinates must be finite, got ({nx}, {ny})"
        )));
    }
    let wrapped_nx = nx.rem_euclid(1.0);
    let clamped_ny = ny.clamp(0.0, 1.0);
    let lng = wrap_lng(wrapped_nx * 360.0 - 180.0)?;
    let n = PI - 2.0 * PI * clamped_ny;
    let lat = n
        .sinh()
        .atan()
        .to_degrees()
        .clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    Ok(LngLat::new(lng, lat))
}

/// Projects a coordinate to the slippy-map tile `(z, x, y)` containing it.
pub fn lng_lat_to_tile(pos: LngLat, zoom: u8) -> Result<TileCoord, MapError> {
    let z = zoom.min(MAX_ZOOM as u8);
    let (nx, ny) = lng_lat_to_norm(pos)?;
    let scale = f64::from(1u32 << z);
    let max_idx = (1u32 << z) - 1;
    let x = ((nx * scale).floor() as i64).rem_euclid(i64::from(1u32 << z)) as u32;
    let y = ((ny * scale).floor() as i64).clamp(0, i64::from(max_idx)) as u32;
    Ok(TileCoord { z, x, y })
}

/// Projects a geographic coordinate to screen points/pixels relative to `center`, `zoom`, and `viewport`.
///
/// Chooses the shortest horizontal wrap relative to `center` so paths crossing near the antimeridian
/// stay continuous in screen space.
pub fn lng_lat_to_screen(
    pos: LngLat,
    center: LngLat,
    zoom: f64,
    viewport: ViewportSize,
) -> Result<ScreenPoint, MapError> {
    let z = clamp_zoom(zoom)?;
    let (px, py) = lng_lat_to_norm(pos)?;
    let (cx, cy) = lng_lat_to_norm(center)?;
    let mut dx_norm = px - cx;
    if dx_norm > 0.5 {
        dx_norm -= 1.0;
    } else if dx_norm < -0.5 {
        dx_norm += 1.0;
    }
    let world_px = TILE_SIZE * 2.0_f64.powf(z);
    let x = f64::from(viewport.width) * 0.5 + dx_norm * world_px;
    let y = f64::from(viewport.height) * 0.5 + (py - cy) * world_px;
    Ok(ScreenPoint::new(x, y))
}

/// Unprojects a screen coordinate `(x, y)` back to WGS 84 `(lng, lat)` for the given camera and viewport.
pub fn screen_to_lng_lat(
    point: ScreenPoint,
    center: LngLat,
    zoom: f64,
    viewport: ViewportSize,
) -> Result<LngLat, MapError> {
    if !point.x.is_finite() || !point.y.is_finite() {
        return Err(MapError::InvalidInput(format!(
            "screen point must be finite, got ({}, {})",
            point.x, point.y
        )));
    }
    let z = clamp_zoom(zoom)?;
    let (cx, cy) = lng_lat_to_norm(center)?;
    let world_px = TILE_SIZE * 2.0_f64.powf(z);
    let nx = cx + (point.x - f64::from(viewport.width) * 0.5) / world_px;
    let ny = cy + (point.y - f64::from(viewport.height) * 0.5) / world_px;
    norm_to_lng_lat(nx, ny)
}

/// Shifts `center` by a screen-space pan delta `(delta_x, delta_y)` in points/pixels.
///
/// Moving the pointer right (`delta_x > 0`) drags the map right, which moves the camera center west.
pub fn pan_center(center: LngLat, zoom: f64, delta_x: f64, delta_y: f64) -> Result<LngLat, MapError> {
    if !delta_x.is_finite() || !delta_y.is_finite() {
        return Err(MapError::InvalidInput("pan delta must be finite".to_owned()));
    }
    let z = clamp_zoom(zoom)?;
    let (cx, cy) = lng_lat_to_norm(center)?;
    let world_px = TILE_SIZE * 2.0_f64.powf(z);
    norm_to_lng_lat(cx - delta_x / world_px, cy - delta_y / world_px)
}

/// Computes all visible tiles and their screen-space placements for the camera and viewport.
pub fn visible_tiles(
    center: LngLat,
    zoom: f64,
    viewport: ViewportSize,
) -> Result<Vec<TilePlacement>, MapError> {
    let _ = viewport.rgba_byte_len()?;
    let z_f = clamp_zoom(zoom)?;
    let z = z_f.floor() as u8;
    let tile_count = 1i64 << z;
    let tile_size_px = TILE_SIZE * 2.0_f64.powf(z_f - f64::from(z));
    let world_px = tile_size_px * (tile_count as f64);

    let (cx, cy) = lng_lat_to_norm(center)?;
    let origin_x = cx * world_px - f64::from(viewport.width) * 0.5;
    let origin_y = cy * world_px - f64::from(viewport.height) * 0.5;

    let x_start = (origin_x / tile_size_px).floor() as i64;
    let x_end = ((origin_x + f64::from(viewport.width)) / tile_size_px).ceil() as i64 - 1;
    let y_start = ((origin_y / tile_size_px).floor() as i64).max(0);
    let y_end =
        (((origin_y + f64::from(viewport.height)) / tile_size_px).ceil() as i64 - 1).min(tile_count - 1);

    let mut placements = Vec::new();
    if y_end < y_start || x_end < x_start {
        return Ok(placements);
    }

    for ty in y_start..=y_end {
        for tx in x_start..=x_end {
            let wrapped_x = tx.rem_euclid(tile_count) as u32;
            placements.push(TilePlacement {
                coord: TileCoord {
                    z,
                    x: wrapped_x,
                    y: ty as u32,
                },
                screen_x: (tx as f64) * tile_size_px - origin_x,
                screen_y: (ty as f64) * tile_size_px - origin_y,
                size_px: tile_size_px,
            });
        }
    }
    Ok(placements)
}

/// Zoom level [`fit_bounds`] picks when the bounds collapse to a single point.
pub const FIT_BOUNDS_MAX_ZOOM: f64 = 19.0;

/// Computes a camera that frames `points` inside `viewport` with `padding_px` of margin
/// on every side, mirroring Genio's `fitBounds(points, { padding: [40, 40] })`.
///
/// The center is the midpoint of the points' Web Mercator bounds and the zoom is the
/// largest value at which the bounds fit inside the padded viewport (capped at
/// [`FIT_BOUNDS_MAX_ZOOM`], clamped to `[MIN_ZOOM, MAX_ZOOM]`). Longitudes are wrapped
/// individually before projection, so bounds spanning the antimeridian frame the whole
/// world. Returns [`MapError::InvalidInput`] for an empty point list, a non-finite
/// coordinate, or a padding that leaves no drawable viewport area.
pub fn fit_bounds(points: &[LngLat], viewport: ViewportSize, padding_px: f64) -> Result<MapCamera, MapError> {
    let _ = viewport.rgba_byte_len()?;
    if points.is_empty() {
        return Err(MapError::InvalidInput("fit_bounds requires at least one point".to_owned()));
    }
    if !padding_px.is_finite() || padding_px < 0.0 {
        return Err(MapError::InvalidInput(format!(
            "padding must be finite and non-negative, got {padding_px}"
        )));
    }
    let avail_w = f64::from(viewport.width) - 2.0 * padding_px;
    let avail_h = f64::from(viewport.height) - 2.0 * padding_px;
    if avail_w <= 0.0 || avail_h <= 0.0 {
        return Err(MapError::InvalidInput(format!(
            "padding {padding_px} leaves no drawable viewport area in {}x{}",
            viewport.width, viewport.height
        )));
    }

    let (mut min_nx, mut min_ny, mut max_nx, mut max_ny) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for point in points {
        let (nx, ny) = lng_lat_to_norm(*point)?;
        min_nx = min_nx.min(nx);
        max_nx = max_nx.max(nx);
        min_ny = min_ny.min(ny);
        max_ny = max_ny.max(ny);
    }

    let span_x = max_nx - min_nx;
    let span_y = max_ny - min_ny;
    let mut zoom = FIT_BOUNDS_MAX_ZOOM;
    if span_x > 0.0 {
        zoom = zoom.min((avail_w / (span_x * TILE_SIZE)).log2());
    }
    if span_y > 0.0 {
        zoom = zoom.min((avail_h / (span_y * TILE_SIZE)).log2());
    }
    let zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    let center = norm_to_lng_lat((min_nx + max_nx) * 0.5, (min_ny + max_ny) * 0.5)?;
    Ok(MapCamera {
        center,
        zoom,
        bearing: None,
        pitch: None,
    })
}
