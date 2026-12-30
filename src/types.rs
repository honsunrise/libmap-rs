//! Public map data types shared across pure-Rust callers, TSX bindings, and native adapters.

#[cfg(feature = "nsh")]
use nsh_core::geometry::{Point, Points};
use serde::{Deserialize, Serialize};

use crate::error::MapError;

/// A geographic coordinate in WGS 84 decimal degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct LngLat {
    /// Longitude in degrees (`-180.0..=180.0`).
    pub lng: f64,
    /// Latitude in degrees (`-90.0..=90.0`).
    pub lat: f64,
}

impl LngLat {
    /// Creates a coordinate from longitude and latitude in degrees.
    pub const fn new(lng: f64, lat: f64) -> Self {
        Self { lng, lat }
    }
}

/// A 2D screen-space coordinate in logical points relative to the map viewport's top-left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct ScreenPoint {
    /// Horizontal offset in points from the viewport's left edge.
    pub x: f64,
    /// Vertical offset in points from the viewport's top edge.
    pub y: f64,
}

impl ScreenPoint {
    /// Creates a screen coordinate from `(x, y)` in points.
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Converts this screen coordinate to an NSH [`Point<Points>`].
    #[cfg(feature = "nsh")]
    pub fn to_points(self) -> Point<Points> {
        Point::new(Points(self.x as f32), Points(self.y as f32))
    }
}

#[cfg(feature = "nsh")]
impl From<Point<Points>> for ScreenPoint {
    fn from(pt: Point<Points>) -> Self {
        Self {
            x: f64::from(pt.x.0),
            y: f64::from(pt.y.0),
        }
    }
}

#[cfg(feature = "nsh")]
impl From<ScreenPoint> for Point<Points> {
    fn from(pt: ScreenPoint) -> Self {
        pt.to_points()
    }
}

/// Camera viewport state for map projection and rendering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct MapCamera {
    /// Geographic center of the viewport.
    pub center: LngLat,
    /// Web Mercator zoom level (`0.0..=22.0`).
    pub zoom: f64,
    /// Optional clockwise bearing in degrees.
    pub bearing: Option<f64>,
    /// Optional tilt pitch in degrees.
    pub pitch: Option<f64>,
}

impl Default for MapCamera {
    fn default() -> Self {
        Self {
            center: LngLat::new(0.0, 0.0),
            zoom: 2.0,
            bearing: None,
            pitch: None,
        }
    }
}

#[cfg(feature = "nsh")]
nsh_core::static_reactive!(MapCamera: MapCamera);

/// A point marker overlay rendered on the map.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct MapMarker {
    /// Stable marker identifier emitted in `MarkerPress` events.
    pub id: String,
    /// Geographic anchor of the marker.
    pub position: LngLat,
    /// Optional accessible label or title.
    pub title: Option<String>,
    /// Optional CSS hex or named color (e.g., `"#ef4444"`).
    pub color: Option<String>,
    /// Optional outer diameter in logical pixels (`None` renders the default 18 px pin).
    pub size: Option<f32>,
}

impl MapMarker {
    /// Validated outer diameter in logical pixels, defaulting to [`DEFAULT_MARKER_SIZE_PX`].
    pub fn pixel_size(&self) -> Result<f32, MapError> {
        match self.size {
            Some(size) => validate_marker_size(size),
            None => Ok(DEFAULT_MARKER_SIZE_PX),
        }
    }
}

/// A polyline overlay rendered on the map.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct MapPolyline {
    /// Polyline identifier.
    pub id: String,
    /// Ordered vertices in WGS 84 coordinates.
    pub points: Vec<LngLat>,
    /// Optional CSS hex or named stroke color (e.g., `"#2563eb"`).
    pub color: Option<String>,
    /// Optional stroke width in logical points.
    pub width: Option<f32>,
}

/// Rendering backend selected by map views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::PropEnum))]
#[serde(rename_all = "camelCase")]
pub enum MapRenderMode {
    /// Pure-Rust Web Mercator tile + GeoJSON + marker/polyline RGBA compositor.
    #[default]
    Raster,
    /// Host-registered native view (`nsh-map.mapview`) via platform adapters.
    Native,
}

/// Integer slippy-map tile coordinate (`z/x/y`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileCoord {
    /// Zoom level (`0..=22`).
    pub z: u8,
    /// Column index (`0..2^z`).
    pub x: u32,
    /// Row index (`0..2^z`).
    pub y: u32,
}

/// Maximum pixel count permitted for a single raster map viewport (`4096 * 4096` = 64 MiB RGBA8).
pub const MAX_VIEWPORT_PIXELS: usize = 4096 * 4096;
/// Maximum permitted stroke width in logical pixels for polylines and GeoJSON strokes.
pub const MAX_STROKE_WIDTH_PX: f32 = 256.0;
/// Maximum permitted point radius in logical pixels for GeoJSON point overlays.
pub const MAX_POINT_RADIUS_PX: f32 = 256.0;
/// Default outer diameter in logical pixels of a [`MapMarker`] pin.
pub const DEFAULT_MARKER_SIZE_PX: f32 = 18.0;
/// Maximum permitted outer diameter in logical pixels for [`MapMarker`] pins.
pub const MAX_MARKER_SIZE_PX: f32 = 256.0;

/// Validates that `width` is finite and within `(0, MAX_STROKE_WIDTH_PX]`.
pub fn validate_stroke_width(width: f32) -> Result<f32, MapError> {
    if !width.is_finite() || width <= 0.0 || width > MAX_STROKE_WIDTH_PX {
        return Err(MapError::InvalidInput(format!(
            "stroke width must be finite in (0, {MAX_STROKE_WIDTH_PX}], got {width}"
        )));
    }
    Ok(width)
}

/// Validates that `size` is finite and within `(0, MAX_MARKER_SIZE_PX]`.
pub fn validate_marker_size(size: f32) -> Result<f32, MapError> {
    if !size.is_finite() || size <= 0.0 || size > MAX_MARKER_SIZE_PX {
        return Err(MapError::InvalidInput(format!(
            "marker size must be finite in (0, {MAX_MARKER_SIZE_PX}], got {size}"
        )));
    }
    Ok(size)
}

/// Validates that `radius` is finite and within `(0, MAX_POINT_RADIUS_PX]`.
pub fn validate_point_radius(radius: f32) -> Result<f32, MapError> {
    if !radius.is_finite() || radius <= 0.0 || radius > MAX_POINT_RADIUS_PX {
        return Err(MapError::InvalidInput(format!(
            "point radius must be finite in (0, {MAX_POINT_RADIUS_PX}], got {radius}"
        )));
    }
    Ok(radius)
}

/// Explicit pixel/point dimensions of a raster map viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewportSize {
    /// Viewport width in pixels/points (`>= 1`).
    pub width: u32,
    /// Viewport height in pixels/points (`>= 1`).
    pub height: u32,
}

impl ViewportSize {
    /// Validates and constructs a non-zero, bounded viewport size.
    pub fn new(width: u32, height: u32) -> Result<Self, MapError> {
        let size = Self { width, height };
        let _ = size.rgba_byte_len()?;
        Ok(size)
    }

    /// Computes the validated straight-RGBA8 byte buffer length (`width * height * 4`)
    /// within [`MAX_VIEWPORT_PIXELS`], returning [`MapError::InvalidInput`] on zero,
    /// overflow, or excessive dimensions.
    pub fn rgba_byte_len(self) -> Result<usize, MapError> {
        if self.width == 0 || self.height == 0 {
            return Err(MapError::InvalidInput(format!(
                "viewport dimensions must be non-zero, got {}x{}",
                self.width, self.height
            )));
        }
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| {
                MapError::InvalidInput(format!(
                    "viewport dimensions {}x{} overflow pixel count",
                    self.width, self.height
                ))
            })?;
        if pixels > MAX_VIEWPORT_PIXELS {
            return Err(MapError::InvalidInput(format!(
                "viewport dimensions {}x{} ({pixels} pixels) exceed maximum {MAX_VIEWPORT_PIXELS} pixels",
                self.width, self.height
            )));
        }
        pixels
            .checked_mul(4)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                MapError::InvalidInput(format!(
                    "viewport dimensions {}x{} overflow RGBA buffer size",
                    self.width, self.height
                ))
            })
    }
}

/// Parses any standard CSS color (hex, 148 CSS Color Level 4 named colors, `transparent`,
/// `rgb()`/`rgba()`, `hsl()`/`hsla()`, etc.) into straight RGBA8.
pub fn parse_css_color(input: &str) -> Result<[u8; 4], MapError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(MapError::InvalidInput(format!("unsupported color literal `{input}`")));
    }
    let normalized = match trimmed.to_ascii_lowercase().as_str() {
        "grey" => "gray",
        "darkgrey" => "darkgray",
        "darkslategrey" => "darkslategray",
        "dimgrey" => "dimgray",
        "lightgrey" => "lightgray",
        "lightslategrey" => "lightslategray",
        "slategrey" => "slategray",
        _ => trimmed,
    };
    color::parse_color(normalized)
        .map(|parsed| parsed.to_alpha_color::<color::Srgb>().to_rgba8().to_u8_array())
        .map_err(|_| MapError::InvalidInput(format!("unsupported color literal `{input}`")))
}
