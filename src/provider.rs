//! Built-in slippy-map raster tile provider presets.

use crate::error::MapError;
use crate::tiles::expand_tile_url;
use crate::types::TileCoord;

/// A slippy-map raster tile provider preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileProvider {
    /// Stable provider identifier (e.g. `"osm"`).
    pub id: &'static str,
    /// URL template with `{z}`, `{x}`, `{y}`, and optional `{s}` placeholders.
    pub url_template: &'static str,
    /// Highest zoom level the provider serves.
    pub max_zoom: u8,
    /// Attribution text to display alongside the tiles.
    pub attribution: &'static str,
}

/// OpenStreetMap standard raster tiles (`https://tile.openstreetmap.org/{z}/{x}/{y}.png`).
///
/// Follows the OSM tile usage policy: `max_zoom` 19, attribution
/// "© OpenStreetMap contributors", and every HTTP tile request identifies the
/// client with [`crate::tiles::TILE_USER_AGENT`]. Hosts still need to allow
/// `tile.openstreetmap.org` in their network capabilities.
pub const OSM: TileProvider = TileProvider {
    id: "osm",
    url_template: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    max_zoom: 19,
    attribution: "© OpenStreetMap contributors",
};

impl TileProvider {
    /// Expands `coord` into the provider's tile URL, rejecting zooms above `max_zoom`.
    pub fn tile_url(&self, coord: TileCoord) -> Result<String, MapError> {
        if coord.z > self.max_zoom {
            return Err(MapError::InvalidInput(format!(
                "tile zoom {} exceeds provider `{}` max zoom {}",
                coord.z, self.id, self.max_zoom
            )));
        }
        expand_tile_url(self.url_template, coord)
    }

    /// Clamps a zoom level into the provider's supported range `[0, max_zoom]`.
    pub fn clamp_zoom(&self, zoom: f64) -> f64 {
        if zoom.is_finite() {
            zoom.clamp(0.0, f64::from(self.max_zoom))
        } else {
            0.0
        }
    }
}
