//! Pure-Rust straight-RGBA8 compositor for Web Mercator tiles, GeoJSON, polylines, and markers.

use std::collections::HashMap;

use crate::error::MapError;
use crate::geojson::{GeoJsonDocument, GeoJsonGeometry, GeoJsonStyle};
use crate::projection::{MAX_ZOOM, MIN_ZOOM, TILE_SIZE, TilePlacement, lng_lat_to_screen, visible_tiles};
use crate::tiles::DecodedTile;
use crate::types::{
    LngLat, MapCamera, MapMarker, MapPolyline, ScreenPoint, ViewportSize, parse_css_color,
    validate_point_radius, validate_stroke_width,
};

const MAX_PERIODIC_WORLD_COPIES: usize = 65_536;
const DENSE_COVERAGE_PIXEL_LIMIT: usize = 1_048_576;
const MAX_STROKE_SEGMENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_STROKE_SEGMENTS: usize = MAX_STROKE_SEGMENT_BYTES / std::mem::size_of::<VisibleSegment>();

#[derive(Clone, Copy)]
struct VisibleSegment {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
}

/// Default background color for map frames when no custom color is supplied.
pub const DEFAULT_BACKGROUND_RGBA: [u8; 4] = [234, 240, 246, 255];
/// Default subtle grid line color rendered beneath tiles.
pub const DEFAULT_GRID_RGBA: [u8; 4] = [208, 218, 228, 255];
/// Default marker pin color (`#ef4444`).
pub const DEFAULT_MARKER_RGBA: [u8; 4] = [239, 68, 68, 255];
/// Default polyline stroke color (`#2563eb`).
pub const DEFAULT_POLYLINE_RGBA: [u8; 4] = [37, 99, 235, 255];

/// Composites tiles, GeoJSON geometries, polylines, and markers into a straight-RGBA8 pixel buffer.
#[allow(clippy::too_many_arguments)]
pub fn composite_map_rgba(
    viewport: ViewportSize,
    camera: MapCamera,
    tiles: &[(TilePlacement, DecodedTile)],
    geojson: Option<&GeoJsonDocument>,
    polylines: &[MapPolyline],
    markers: &[MapMarker],
    background_rgba: [u8; 4],
    grid_rgba: [u8; 4],
) -> Result<Vec<u8>, MapError> {
    let byte_len = viewport.rgba_byte_len()?;
    for (_, tile) in tiles {
        let expected_len = (tile.width as usize)
            .checked_mul(tile.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                MapError::InvalidInput(format!(
                    "tile dimensions {}x{} overflow RGBA buffer size",
                    tile.width, tile.height
                ))
            })?;
        if tile.rgba.len() != expected_len {
            return Err(MapError::InvalidInput(format!(
                "decoded tile RGBA length {} does not match {}x{} ({expected_len} bytes)",
                tile.rgba.len(),
                tile.width,
                tile.height
            )));
        }
    }

    // Draw subtle tile-grid lines underneath so offline / loading views retain spatial structure.
    let grid_placements = visible_tiles(camera.center, camera.zoom, viewport)?;

    let mut pixels = Vec::new();
    pixels.try_reserve_exact(byte_len).map_err(|_| {
        MapError::InvalidInput(format!(
            "failed to allocate {byte_len} bytes for {}x{} viewport",
            viewport.width, viewport.height
        ))
    })?;
    pixels.resize(byte_len, 0u8);
    for chunk in pixels.as_chunks_mut::<4>().0 {
        chunk.copy_from_slice(&background_rgba);
    }

    for placement in &grid_placements {
        draw_tile_grid_outline(&mut pixels, viewport, placement, grid_rgba);
    }

    // Composite fetched raster tiles.
    for (placement, tile) in tiles {
        blit_tile(&mut pixels, viewport, placement, tile);
    }

    // Render GeoJSON features (polygons first, then lines, then points).
    if let Some(doc) = geojson {
        for feature in &doc.features {
            validate_stroke_width(feature.style.stroke_width)?;
            validate_point_radius(feature.style.point_radius)?;
            if let Some(geom) = &feature.geometry {
                render_geojson_geometry(&mut pixels, viewport, camera, geom, &feature.style)?;
            }
        }
    }

    // Render explicit MapPolyline overlays.
    for polyline in polylines {
        if let Some(w) = polyline.width {
            validate_stroke_width(w)?;
        }
        if polyline.points.len() < 2 {
            continue;
        }
        let color = match polyline.color.as_deref() {
            Some(c) => parse_css_color(c)?,
            None => DEFAULT_POLYLINE_RGBA,
        };
        let stroke_w = polyline.width.unwrap_or(3.0).max(0.5);
        render_polyline(&mut pixels, viewport, camera, &polyline.points, color, stroke_w)?;
    }

    // Render MapMarker overlays on top across all visible periodic world copies.
    let marker_world_px = world_width_px(camera.zoom);
    for marker in markers {
        let color = match marker.color.as_deref() {
            Some(c) => parse_css_color(c)?,
            None => DEFAULT_MARKER_RGBA,
        };
        let size = marker.pixel_size()?;
        let extent = f64::from(size) * 0.5 + 1.0;
        let screen = lng_lat_to_screen(marker.position, camera.center, camera.zoom, viewport)?;
        for shift_x in
            periodic_world_shifts(screen.x - extent, screen.x + extent, marker_world_px, viewport.width)?
        {
            draw_marker_pin(&mut pixels, viewport, screen.x + shift_x, screen.y, color, size);
        }
    }

    Ok(pixels)
}

/// Composites a raster frame while isolating per-overlay rendering failures
/// (such as stroke segment budget errors) so tiles and healthy overlays remain visible.
#[allow(clippy::too_many_arguments)]
pub fn composite_map_rgba_isolated(
    viewport: ViewportSize,
    camera: MapCamera,
    tiles: &[(TilePlacement, DecodedTile)],
    geojson: Option<&GeoJsonDocument>,
    polylines: &[MapPolyline],
    markers: &[MapMarker],
    background_rgba: [u8; 4],
    grid_rgba: [u8; 4],
) -> Result<(Vec<u8>, Vec<(String, String)>), MapError> {
    let mut pixels = composite_map_rgba(viewport, camera, tiles, None, &[], &[], background_rgba, grid_rgba)?;
    let mut overlay_errors = Vec::new();

    if let Some(doc) = geojson {
        for feature in &doc.features {
            if let Err(err) = validate_stroke_width(feature.style.stroke_width)
                .and_then(|_| validate_point_radius(feature.style.point_radius))
            {
                overlay_errors.push(("geojson".to_owned(), err.to_string()));
                continue;
            }
            if let Some(geom) = &feature.geometry
                && let Err(err) = render_geojson_geometry(&mut pixels, viewport, camera, geom, &feature.style)
            {
                overlay_errors.push(("geojson".to_owned(), err.to_string()));
            }
        }
    }

    for polyline in polylines {
        if let Some(w) = polyline.width
            && let Err(err) = validate_stroke_width(w)
        {
            overlay_errors.push((format!("polyline:{}", polyline.id), err.to_string()));
            continue;
        }
        if polyline.points.len() < 2 {
            continue;
        }
        let color = match polyline.color.as_deref() {
            Some(c) => match parse_css_color(c) {
                Ok(rgba) => rgba,
                Err(err) => {
                    overlay_errors.push((format!("polyline:{}", polyline.id), err.to_string()));
                    continue;
                },
            },
            None => DEFAULT_POLYLINE_RGBA,
        };
        let stroke_w = polyline.width.unwrap_or(3.0).max(0.5);
        if let Err(err) = render_polyline(&mut pixels, viewport, camera, &polyline.points, color, stroke_w) {
            overlay_errors.push((format!("polyline:{}", polyline.id), err.to_string()));
        }
    }

    let marker_world_px = world_width_px(camera.zoom);
    for marker in markers {
        let color = match marker.color.as_deref() {
            Some(c) => match parse_css_color(c) {
                Ok(rgba) => rgba,
                Err(err) => {
                    overlay_errors.push((format!("marker:{}", marker.id), err.to_string()));
                    continue;
                },
            },
            None => DEFAULT_MARKER_RGBA,
        };
        let size = match marker.pixel_size() {
            Ok(size) => size,
            Err(err) => {
                overlay_errors.push((format!("marker:{}", marker.id), err.to_string()));
                continue;
            },
        };
        let extent = f64::from(size) * 0.5 + 1.0;
        match lng_lat_to_screen(marker.position, camera.center, camera.zoom, viewport).and_then(|screen| {
            periodic_world_shifts(screen.x - extent, screen.x + extent, marker_world_px, viewport.width)
                .map(|shifts| (screen, shifts))
        }) {
            Ok((screen, shifts)) => {
                for shift_x in shifts {
                    draw_marker_pin(&mut pixels, viewport, screen.x + shift_x, screen.y, color, size);
                }
            },
            Err(err) => {
                overlay_errors.push((format!("marker:{}", marker.id), err.to_string()));
            },
        }
    }

    Ok((pixels, overlay_errors))
}

/// Finds the closest marker whose screen position lies within `hit_radius_px` of `point`,
/// checking periodic world copies visible in `viewport`.
pub fn hit_test_markers<'a>(
    point: ScreenPoint,
    markers: &'a [MapMarker],
    camera: MapCamera,
    viewport: ViewportSize,
    hit_radius_px: f64,
) -> Result<Option<&'a MapMarker>, MapError> {
    let world_px = world_width_px(camera.zoom);
    let vp_w = f64::from(viewport.width);
    let mut best: Option<(&'a MapMarker, f64)> = None;
    for marker in markers {
        let marker_hit_radius = marker
            .pixel_size()
            .map(|size| hit_radius_px.max(f64::from(size) * 0.5 + 5.0))
            .unwrap_or(hit_radius_px);
        let projected = lng_lat_to_screen(marker.position, camera.center, camera.zoom, viewport)?;
        let shift = if world_px > 0.0 {
            ((point.x - projected.x) / world_px).round() * world_px
        } else {
            0.0
        };
        let mx = projected.x + shift;
        if mx < -marker_hit_radius || mx > vp_w + marker_hit_radius {
            continue;
        }
        let dist = (mx - point.x).hypot(projected.y - point.y);
        if dist <= marker_hit_radius && best.is_none_or(|(_, best_dist)| dist < best_dist) {
            best = Some((marker, dist));
        }
    }
    Ok(best.map(|(m, _)| m))
}

fn draw_tile_grid_outline(
    pixels: &mut [u8],
    viewport: ViewportSize,
    placement: &TilePlacement,
    grid_rgba: [u8; 4],
) {
    let x0 = placement.screen_x.round() as i32;
    let y0 = placement.screen_y.round() as i32;
    let x1 = (placement.screen_x + placement.size_px).round() as i32;
    let y1 = (placement.screen_y + placement.size_px).round() as i32;
    let vw = viewport.width as i32;
    let vh = viewport.height as i32;

    if x0 >= 0 && x0 < vw {
        for y in y0.max(0)..y1.min(vh) {
            blend_pixel(pixels, viewport.width, x0 as u32, y as u32, grid_rgba);
        }
    }
    if y0 >= 0 && y0 < vh {
        for x in x0.max(0)..x1.min(vw) {
            blend_pixel(pixels, viewport.width, x as u32, y0 as u32, grid_rgba);
        }
    }
}

fn blit_tile(pixels: &mut [u8], viewport: ViewportSize, placement: &TilePlacement, tile: &DecodedTile) {
    if tile.width == 0 || tile.height == 0 || placement.size_px <= 0.0 {
        return;
    }
    let vw = viewport.width as i32;
    let vh = viewport.height as i32;
    let dst_x0 = ((placement.screen_x - 0.5).ceil() as i32).max(0);
    let dst_y0 = ((placement.screen_y - 0.5).ceil() as i32).max(0);
    let dst_x1 = ((placement.screen_x + placement.size_px - 0.5).ceil() as i32).min(vw);
    let dst_y1 = ((placement.screen_y + placement.size_px - 0.5).ceil() as i32).min(vh);

    if dst_x0 >= dst_x1 || dst_y0 >= dst_y1 {
        return;
    }

    let inv_size = 1.0 / placement.size_px;
    let tw = tile.width as usize;
    let th = tile.height as usize;

    for dy in dst_y0..dst_y1 {
        let v = ((f64::from(dy) + 0.5 - placement.screen_y) * inv_size).clamp(0.0, 0.999_999);
        let sy = ((v * th as f64) as usize).min(th - 1);
        for dx in dst_x0..dst_x1 {
            let u = ((f64::from(dx) + 0.5 - placement.screen_x) * inv_size).clamp(0.0, 0.999_999);
            let sx = ((u * tw as f64) as usize).min(tw - 1);
            let src_idx = (sy * tw + sx) * 4;
            let src = [
                tile.rgba[src_idx],
                tile.rgba[src_idx + 1],
                tile.rgba[src_idx + 2],
                tile.rgba[src_idx + 3],
            ];
            blend_pixel(pixels, viewport.width, dx as u32, dy as u32, src);
        }
    }
}

fn render_geojson_geometry(
    pixels: &mut [u8],
    viewport: ViewportSize,
    camera: MapCamera,
    geom: &GeoJsonGeometry,
    style: &GeoJsonStyle,
) -> Result<(), MapError> {
    match geom {
        GeoJsonGeometry::Point(pt) => {
            render_geojson_point(pixels, viewport, camera, *pt, style)?;
        },
        GeoJsonGeometry::MultiPoint(pts) => {
            for pt in pts {
                render_geojson_point(pixels, viewport, camera, *pt, style)?;
            }
        },
        GeoJsonGeometry::LineString(pts) => {
            render_polyline(pixels, viewport, camera, pts, style.stroke, style.stroke_width)?;
        },
        GeoJsonGeometry::MultiLineString(lines) => {
            for line in lines {
                render_polyline(pixels, viewport, camera, line, style.stroke, style.stroke_width)?;
            }
        },
        GeoJsonGeometry::Polygon(rings) => {
            render_polygon(pixels, viewport, camera, rings, style)?;
        },
        GeoJsonGeometry::MultiPolygon(polys) => {
            for rings in polys {
                render_polygon(pixels, viewport, camera, rings, style)?;
            }
        },
        GeoJsonGeometry::GeometryCollection(items) => {
            for item in items {
                render_geojson_geometry(pixels, viewport, camera, item, style)?;
            }
        },
    }
    Ok(())
}

fn render_geojson_point(
    pixels: &mut [u8],
    viewport: ViewportSize,
    camera: MapCamera,
    pt: LngLat,
    style: &GeoJsonStyle,
) -> Result<(), MapError> {
    let s = lng_lat_to_screen(pt, camera.center, camera.zoom, viewport)?;
    let world_px = world_width_px(camera.zoom);
    let pad = f64::from(style.point_radius) + 2.5;
    for shift_x in periodic_world_shifts(s.x - pad, s.x + pad, world_px, viewport.width)? {
        draw_filled_circle(pixels, viewport, s.x + shift_x, s.y, style.point_radius, style.fill);
        draw_circle_outline(pixels, viewport, s.x + shift_x, s.y, style.point_radius, 1.5, style.stroke);
    }
    Ok(())
}

fn world_width_px(zoom: f64) -> f64 {
    let clamped = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    TILE_SIZE * 2.0_f64.powf(clamped)
}

fn unwrap_ring_or_path(
    points: &[LngLat],
    camera: MapCamera,
    viewport: ViewportSize,
    is_polygon_ring: bool,
) -> Result<(Vec<ScreenPoint>, f64, f64, f64, f64), MapError> {
    let world_px = world_width_px(camera.zoom);
    let mut unwrapped = Vec::new();
    unwrapped.try_reserve_exact(points.len()).map_err(|_| {
        MapError::InvalidInput(format!("failed to allocate path buffer for {} vertices", points.len()))
    })?;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut prev: Option<(f64, f64, f64)> = None;
    for pt in points {
        let mut s = lng_lat_to_screen(*pt, camera.center, camera.zoom, viewport)?;
        if let Some((px, prev_lng, prev_lat)) = prev
            && world_px > 0.0
        {
            let mut dlng = pt.lng - prev_lng;
            let explicit_full_world = is_polygon_ring
                && (dlng == 360.0 || dlng == -360.0)
                && prev_lng.abs() == 180.0
                && pt.lng.abs() == 180.0
                && (pt.lat - prev_lat).abs() <= 1e-12;
            if !explicit_full_world && !(-180.0..=180.0).contains(&dlng) {
                dlng = (dlng + 180.0).rem_euclid(360.0) - 180.0;
                if dlng == -180.0 && pt.lng > prev_lng {
                    dlng = 180.0;
                }
            }
            s.x = px + (dlng / 360.0) * world_px;
        }
        prev = Some((s.x, pt.lng, pt.lat));
        min_x = min_x.min(s.x);
        max_x = max_x.max(s.x);
        min_y = min_y.min(s.y);
        max_y = max_y.max(s.y);
        unwrapped.push(s);
    }
    Ok((unwrapped, min_x, max_x, min_y, max_y))
}

fn periodic_shift_range(
    min_x: f64,
    max_x: f64,
    world_px: f64,
    viewport_w: u32,
) -> Result<Option<(i64, i64)>, MapError> {
    if world_px <= 0.0 || !min_x.is_finite() || !max_x.is_finite() {
        return Ok(Some((0, 0)));
    }
    let vp_w = f64::from(viewport_w);
    let k_min_f = ((-max_x) / world_px).ceil();
    let k_max_f = ((vp_w - min_x) / world_px).floor();
    if !k_min_f.is_finite() || !k_max_f.is_finite() {
        return Err(MapError::InvalidInput("periodic world copy range is non-finite".to_owned()));
    }
    if k_min_f > k_max_f {
        return Ok(None);
    }
    let count_f = k_max_f - k_min_f + 1.0;
    if !count_f.is_finite() || count_f > MAX_PERIODIC_WORLD_COPIES as f64 {
        return Err(MapError::InvalidInput(format!(
            "periodic world copy count ({count_f}) exceeds maximum {MAX_PERIODIC_WORLD_COPIES}"
        )));
    }
    Ok(Some((k_min_f as i64, k_max_f as i64)))
}

fn periodic_world_shifts(
    min_x: f64,
    max_x: f64,
    world_px: f64,
    viewport_w: u32,
) -> Result<Vec<f64>, MapError> {
    let Some((k_min, k_max)) = periodic_shift_range(min_x, max_x, world_px, viewport_w)? else {
        return Ok(Vec::new());
    };
    let count = (k_max - k_min + 1) as usize;
    let mut shifts = Vec::new();
    shifts
        .try_reserve_exact(count)
        .map_err(|_| MapError::InvalidInput(format!("failed to allocate {count} periodic world shifts")))?;
    for k in k_min..=k_max {
        shifts.push((k as f64) * world_px);
    }
    Ok(shifts)
}

fn render_polyline(
    pixels: &mut [u8],
    viewport: ViewportSize,
    camera: MapCamera,
    points: &[LngLat],
    color: [u8; 4],
    stroke_width: f32,
) -> Result<(), MapError> {
    if points.len() < 2 || color[3] == 0 {
        return Ok(());
    }
    let stroke_w = validate_stroke_width(stroke_width)?.max(0.5);
    let radius = (f64::from(stroke_w) * 0.5).max(0.5);
    let (unwrapped, _, _, _, _) = unwrap_ring_or_path(points, camera, viewport, false)?;
    let world_px = world_width_px(camera.zoom);
    let mut collector = StrokeCollector::new();
    collector.push_periodic_path(&unwrapped, radius, world_px, viewport)?;
    collector.finish(pixels, viewport, radius, color)
}

fn render_polygon(
    pixels: &mut [u8],
    viewport: ViewportSize,
    camera: MapCamera,
    rings: &[Vec<LngLat>],
    style: &GeoJsonStyle,
) -> Result<(), MapError> {
    if rings.is_empty() {
        return Ok(());
    }
    let world_px = world_width_px(camera.zoom);
    let mut screen_rings = Vec::with_capacity(rings.len());
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut outer_center_x: Option<f64> = None;

    for (idx, ring) in rings.iter().enumerate() {
        let mut closed_ring = ring.clone();
        if let (Some(first), Some(last)) = (closed_ring.first().copied(), closed_ring.last().copied())
            && closed_ring.len() >= 2
            && (first.lng != last.lng || first.lat != last.lat)
        {
            closed_ring.push(first);
        }
        let (mut pts, mut rmin_x, mut rmax_x, rmin_y, rmax_y) =
            unwrap_ring_or_path(&closed_ring, camera, viewport, true)?;
        if idx == 0 {
            if rmin_x.is_finite() && rmax_x.is_finite() {
                outer_center_x = Some((rmin_x + rmax_x) * 0.5);
            }
        } else if let Some(outer_cx) = outer_center_x
            && world_px > 0.0
            && rmin_x.is_finite()
            && rmax_x.is_finite()
        {
            let inner_cx = (rmin_x + rmax_x) * 0.5;
            let shift = ((outer_cx - inner_cx) / world_px).round() * world_px;
            if shift != 0.0 {
                for pt in &mut pts {
                    pt.x += shift;
                }
                rmin_x += shift;
                rmax_x += shift;
            }
        }
        min_x = min_x.min(rmin_x);
        max_x = max_x.max(rmax_x);
        min_y = min_y.min(rmin_y);
        max_y = max_y.max(rmax_y);
        screen_rings.push(pts);
    }

    let stroke_w = validate_stroke_width(style.stroke_width)?;
    let radius = (f64::from(stroke_w) * 0.5).max(0.5);
    let shifts = periodic_world_shifts(min_x - radius, max_x + radius, world_px, viewport.width)?;

    if style.fill[3] > 0 {
        let y0 = (min_y.floor() as i32).max(0);
        let y1 = (max_y.ceil() as i32).min(viewport.height as i32 - 1);
        if y0 <= y1 {
            let vw = viewport.width as i32;
            let mut intersections = Vec::new();
            for &shift_x in &shifts {
                let x_lo = ((min_x + shift_x - 0.5).ceil() as i32).max(0);
                let x_hi = ((max_x + shift_x - 0.5).ceil() as i32).min(vw);
                if x_lo >= x_hi {
                    continue;
                }
                for py in y0..=y1 {
                    let sy = f64::from(py) + 0.5;
                    intersections.clear();
                    for ring in &screen_rings {
                        if ring.len() < 2 {
                            continue;
                        }
                        for pair in ring.windows(2) {
                            let a = ScreenPoint::new(pair[0].x + shift_x, pair[0].y);
                            let b = ScreenPoint::new(pair[1].x + shift_x, pair[1].y);
                            collect_scanline_intersection(a, b, sy, &mut intersections);
                        }
                    }
                    intersections.sort_by(f64::total_cmp);
                    for span in intersections.as_chunks::<2>().0 {
                        let sx0 = ((span[0] - 0.5).ceil() as i32).max(x_lo);
                        let sx1 = ((span[1] - 0.5).ceil() as i32).min(x_hi);
                        for px in sx0..sx1 {
                            blend_pixel(pixels, viewport.width, px as u32, py as u32, style.fill);
                        }
                    }
                }
            }
        }
    }

    if style.stroke[3] > 0 {
        let mut collector = StrokeCollector::new();
        for ring in &screen_rings {
            collector.push_periodic_path(ring, radius, world_px, viewport)?;
        }
        collector.finish(pixels, viewport, radius, style.stroke)?;
    }
    Ok(())
}

struct StrokeCollector {
    visible: Vec<VisibleSegment>,
    u_min_x: i32,
    u_min_y: i32,
    u_max_x: i32,
    u_max_y: i32,
}

impl StrokeCollector {
    fn new() -> Self {
        Self {
            visible: Vec::new(),
            u_min_x: i32::MAX,
            u_min_y: i32::MAX,
            u_max_x: i32::MIN,
            u_max_y: i32::MIN,
        }
    }

    fn push_periodic_path(
        &mut self,
        unwrapped: &[ScreenPoint],
        radius: f64,
        world_px: f64,
        viewport: ViewportSize,
    ) -> Result<(), MapError> {
        let pad = radius + 1.0;
        let max_vp_x = viewport.width as i32 - 1;
        let max_vp_y = viewport.height as i32 - 1;

        for pair in unwrapped.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let min_y = ((a.y.min(b.y) - pad).floor() as i32).max(0);
            let max_y = ((a.y.max(b.y) + pad).ceil() as i32).min(max_vp_y);
            if min_y > max_y {
                continue;
            }
            let seg_min_x = a.x.min(b.x) - pad;
            let seg_max_x = a.x.max(b.x) + pad;
            let Some((k_min, k_max)) = periodic_shift_range(seg_min_x, seg_max_x, world_px, viewport.width)?
            else {
                continue;
            };
            for k in k_min..=k_max {
                let shift_x = (k as f64) * world_px;
                let x0 = a.x + shift_x;
                let x1 = b.x + shift_x;
                let min_x = ((x0.min(x1) - pad).floor() as i32).max(0);
                let max_x = ((x0.max(x1) + pad).ceil() as i32).min(max_vp_x);
                if min_x <= max_x {
                    if self.visible.len() >= MAX_STROKE_SEGMENTS {
                        return Err(MapError::InvalidInput(format!(
                            "visible stroke segments exceed {MAX_STROKE_SEGMENT_BYTES} byte geometry budget"
                        )));
                    }
                    self.visible.try_reserve(1).map_err(|_| {
                        MapError::InvalidInput("failed to allocate stroke segment buffer".to_owned())
                    })?;
                    self.u_min_x = self.u_min_x.min(min_x);
                    self.u_min_y = self.u_min_y.min(min_y);
                    self.u_max_x = self.u_max_x.max(max_x);
                    self.u_max_y = self.u_max_y.max(max_y);
                    self.visible.push(VisibleSegment {
                        x0,
                        y0: a.y,
                        x1,
                        y1: b.y,
                        min_x,
                        min_y,
                        max_x,
                        max_y,
                    });
                }
            }
        }
        Ok(())
    }

    fn finish(
        self,
        pixels: &mut [u8],
        viewport: ViewportSize,
        radius: f64,
        color: [u8; 4],
    ) -> Result<(), MapError> {
        if color[3] == 0 || self.visible.is_empty() {
            return Ok(());
        }
        if self.visible.len() == 1 {
            let seg = self.visible[0];
            rasterize_segment(
                seg.x0,
                seg.y0,
                seg.x1,
                seg.y1,
                seg.min_x,
                seg.min_y,
                seg.max_x,
                seg.max_y,
                radius,
                color[3],
                |px, py, alpha| {
                    blend_pixel(pixels, viewport.width, px, py, [color[0], color[1], color[2], alpha]);
                },
            );
            return Ok(());
        }

        let bw = (self.u_max_x - self.u_min_x + 1) as usize;
        let bh = (self.u_max_y - self.u_min_y + 1) as usize;
        if let Some(area) = bw.checked_mul(bh)
            && area <= DENSE_COVERAGE_PIXEL_LIMIT
        {
            let mut alpha_buf = Vec::new();
            alpha_buf.try_reserve_exact(area).map_err(|_| {
                MapError::InvalidInput(format!("failed to allocate {area} byte stroke coverage buffer"))
            })?;
            alpha_buf.resize(area, 0u8);
            for seg in self.visible {
                rasterize_segment(
                    seg.x0,
                    seg.y0,
                    seg.x1,
                    seg.y1,
                    seg.min_x,
                    seg.min_y,
                    seg.max_x,
                    seg.max_y,
                    radius,
                    color[3],
                    |px, py, alpha| {
                        let idx = (py as usize - self.u_min_y as usize) * bw
                            + (px as usize - self.u_min_x as usize);
                        if alpha > alpha_buf[idx] {
                            alpha_buf[idx] = alpha;
                        }
                    },
                );
            }
            for row in 0..bh {
                let py = (self.u_min_y as usize + row) as u32;
                let row_start = row * bw;
                for col in 0..bw {
                    let alpha = alpha_buf[row_start + col];
                    if alpha > 0 {
                        let px = (self.u_min_x as usize + col) as u32;
                        blend_pixel(pixels, viewport.width, px, py, [color[0], color[1], color[2], alpha]);
                    }
                }
            }
        } else {
            let mut alpha_map: HashMap<u64, u8> = HashMap::new();
            for seg in self.visible {
                rasterize_segment(
                    seg.x0,
                    seg.y0,
                    seg.x1,
                    seg.y1,
                    seg.min_x,
                    seg.min_y,
                    seg.max_x,
                    seg.max_y,
                    radius,
                    color[3],
                    |px, py, alpha| {
                        let key = (u64::from(py) << 32) | u64::from(px);
                        alpha_map
                            .entry(key)
                            .and_modify(|cur| {
                                if alpha > *cur {
                                    *cur = alpha;
                                }
                            })
                            .or_insert(alpha);
                    },
                );
            }
            for (key, alpha) in alpha_map {
                let py = (key >> 32) as u32;
                let px = (key & 0xffff_ffff) as u32;
                blend_pixel(pixels, viewport.width, px, py, [color[0], color[1], color[2], alpha]);
            }
        }
        Ok(())
    }
}

fn collect_scanline_intersection(a: ScreenPoint, b: ScreenPoint, sy: f64, out: &mut Vec<f64>) {
    if (a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy) {
        let t = (sy - a.y) / (b.y - a.y);
        out.push(a.x + t * (b.x - a.x));
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_segment(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
    radius: f64,
    base_alpha: u8,
    mut emit: impl FnMut(u32, u32, u8),
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;

    for py in min_y..=max_y {
        let cy = f64::from(py) + 0.5;
        for px in min_x..=max_x {
            let cx = f64::from(px) + 0.5;
            let dist = if len_sq <= 1e-9 {
                (cx - x0).hypot(cy - y0)
            } else {
                let t = (((cx - x0) * dx + (cy - y0) * dy) / len_sq).clamp(0.0, 1.0);
                (cx - (x0 + t * dx)).hypot(cy - (y0 + t * dy))
            };
            let cov = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let alpha = ((f64::from(base_alpha) * cov).round() as u32).min(255) as u8;
                if alpha > 0 {
                    emit(px as u32, py as u32, alpha);
                }
            }
        }
    }
}

fn draw_marker_pin(pixels: &mut [u8], viewport: ViewportSize, cx: f64, cy: f64, color: [u8; 4], size: f32) {
    // Crisp white outer halo + colored body + white center dot, scaled from the 18 px pin.
    let scale = size / crate::types::DEFAULT_MARKER_SIZE_PX;
    draw_filled_circle(pixels, viewport, cx, cy, 9.0 * scale, [255, 255, 255, 255]);
    draw_filled_circle(pixels, viewport, cx, cy, 7.0 * scale, color);
    draw_filled_circle(pixels, viewport, cx, cy, 2.5 * scale, [255, 255, 255, 255]);
}

fn draw_filled_circle(
    pixels: &mut [u8],
    viewport: ViewportSize,
    cx: f64,
    cy: f64,
    radius: f32,
    color: [u8; 4],
) {
    if color[3] == 0 || radius <= 0.0 {
        return;
    }
    let r = f64::from(radius);
    let min_x = ((cx - r - 1.0).floor() as i32).max(0);
    let min_y = ((cy - r - 1.0).floor() as i32).max(0);
    let max_x = ((cx + r + 1.0).ceil() as i32).min(viewport.width as i32 - 1);
    let max_y = ((cy + r + 1.0).ceil() as i32).min(viewport.height as i32 - 1);

    for py in min_y..=max_y {
        let sy = f64::from(py) + 0.5;
        for px in min_x..=max_x {
            let sx = f64::from(px) + 0.5;
            let dist = (sx - cx).hypot(sy - cy);
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let alpha = ((f64::from(color[3]) * cov).round() as u32).min(255) as u8;
                blend_pixel(
                    pixels,
                    viewport.width,
                    px as u32,
                    py as u32,
                    [color[0], color[1], color[2], alpha],
                );
            }
        }
    }
}

fn draw_circle_outline(
    pixels: &mut [u8],
    viewport: ViewportSize,
    cx: f64,
    cy: f64,
    radius: f32,
    stroke_width: f32,
    color: [u8; 4],
) {
    if color[3] == 0 || radius <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let r = f64::from(radius);
    let half = f64::from(stroke_width) * 0.5;
    let min_x = ((cx - r - half - 1.0).floor() as i32).max(0);
    let min_y = ((cy - r - half - 1.0).floor() as i32).max(0);
    let max_x = ((cx + r + half + 1.0).ceil() as i32).min(viewport.width as i32 - 1);
    let max_y = ((cy + r + half + 1.0).ceil() as i32).min(viewport.height as i32 - 1);

    for py in min_y..=max_y {
        let sy = f64::from(py) + 0.5;
        for px in min_x..=max_x {
            let sx = f64::from(px) + 0.5;
            let dist = ((sx - cx).hypot(sy - cy) - r).abs();
            let cov = (half + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let alpha = ((f64::from(color[3]) * cov).round() as u32).min(255) as u8;
                blend_pixel(
                    pixels,
                    viewport.width,
                    px as u32,
                    py as u32,
                    [color[0], color[1], color[2], alpha],
                );
            }
        }
    }
}

#[inline]
fn blend_pixel(pixels: &mut [u8], stride_w: u32, x: u32, y: u32, src: [u8; 4]) {
    let sa = u32::from(src[3]);
    if sa == 0 {
        return;
    }
    let idx = ((y as usize) * (stride_w as usize) + (x as usize)) * 4;
    if sa == 255 {
        pixels[idx..idx + 4].copy_from_slice(&src);
        return;
    }
    let da = u32::from(pixels[idx + 3]);
    if da == 255 {
        let inv = 255 - sa;
        pixels[idx] = ((u32::from(src[0]) * sa + u32::from(pixels[idx]) * inv + 127) / 255) as u8;
        pixels[idx + 1] = ((u32::from(src[1]) * sa + u32::from(pixels[idx + 1]) * inv + 127) / 255) as u8;
        pixels[idx + 2] = ((u32::from(src[2]) * sa + u32::from(pixels[idx + 2]) * inv + 127) / 255) as u8;
        pixels[idx + 3] = 255;
        return;
    }
    let inv = 255 - sa;
    let out_a_255 = sa * 255 + da * inv;
    if out_a_255 == 0 {
        pixels[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
        return;
    }
    let out_a = ((out_a_255 + 127) / 255).min(255);
    let r_num = u32::from(src[0]) * sa * 255 + u32::from(pixels[idx]) * da * inv;
    let g_num = u32::from(src[1]) * sa * 255 + u32::from(pixels[idx + 1]) * da * inv;
    let b_num = u32::from(src[2]) * sa * 255 + u32::from(pixels[idx + 2]) * da * inv;
    pixels[idx] = ((r_num + out_a_255 / 2) / out_a_255).min(255) as u8;
    pixels[idx + 1] = ((g_num + out_a_255 / 2) / out_a_255).min(255) as u8;
    pixels[idx + 2] = ((b_num + out_a_255 / 2) / out_a_255).min(255) as u8;
    pixels[idx + 3] = out_a as u8;
}
