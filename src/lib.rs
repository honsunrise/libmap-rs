//! Pure-Rust Web Mercator projection, slippy-map tile cache and fetcher, RFC 7946 GeoJSON
//! parser, marker/polyline geometry, and straight-RGBA8 software map compositor.

pub mod cluster;
pub mod compositor;
pub mod error;
pub mod geojson;
pub mod projection;
pub mod tiles;
pub mod types;

pub use cluster::{
    ClusterOptions, DEFAULT_CLUSTER_DEG, DEFAULT_CLUSTER_MIN_ZOOM, JITTER_EPS_DEG, MapCluster, MarkerLayer,
    cluster_markers, jitter_position, marker_layer,
};
pub use compositor::{
    DEFAULT_BACKGROUND_RGBA, DEFAULT_GRID_RGBA, DEFAULT_MARKER_RGBA, DEFAULT_POLYLINE_RGBA,
    composite_map_rgba, composite_map_rgba_isolated, hit_test_markers,
};
pub use error::MapError;
pub use geojson::{GeoJsonDocument, GeoJsonFeature, GeoJsonGeometry, GeoJsonStyle};
pub use projection::{
    MAX_MERCATOR_LAT, MAX_ZOOM, MIN_ZOOM, TILE_SIZE, TilePlacement, clamp_lat, clamp_zoom, lng_lat_to_norm,
    lng_lat_to_screen, lng_lat_to_tile, norm_to_lng_lat, pan_center, screen_to_lng_lat, visible_tiles,
    wrap_lng,
};
pub use tiles::{
    DEFAULT_TILE_CACHE_MAX_BYTES, DecodedTile, MAX_TILE_BYTES, TileCache, decode_tile_bytes, expand_tile_url,
    fetch_http_tile, fetch_http_tile_with_policy, file_url_to_local_path, read_bounded_file,
    read_contained_asset, read_contained_asset_from_dirs, strip_uri_query_fragment,
};
pub use types::{
    LngLat, MAX_POINT_RADIUS_PX, MAX_STROKE_WIDTH_PX, MAX_VIEWPORT_PIXELS, MapCamera, MapMarker, MapPolyline,
    MapRenderMode, ScreenPoint, TileCoord, ViewportSize, parse_css_color, validate_point_radius,
    validate_stroke_width,
};
