//! Integration tests for `libmap_rs::provider` (OSM preset, zoom cap, attribution, UA).

use libmap_rs::provider::{OSM, TileProvider};
use libmap_rs::{MapError, TILE_USER_AGENT, TileCoord};

#[test]
fn osm_preset_identifies_itself_and_respects_the_tile_policy() {
    assert_eq!(OSM.id, "osm");
    assert_eq!(OSM.url_template, "https://tile.openstreetmap.org/{z}/{x}/{y}.png");
    assert_eq!(OSM.max_zoom, 19);
    assert_eq!(OSM.attribution, "© OpenStreetMap contributors");
    assert!(TILE_USER_AGENT.starts_with("libmap-rs/"));
    assert!(TILE_USER_AGENT.contains("libmap-rs"));
}

#[test]
fn tile_url_expands_coordinates_and_rejects_zooms_above_max_zoom() {
    let url = OSM
        .tile_url(TileCoord { z: 19, x: 1, y: 2 })
        .expect("valid OSM tile");
    assert_eq!(url, "https://tile.openstreetmap.org/19/1/2.png");

    let err = OSM
        .tile_url(TileCoord { z: 20, x: 1, y: 2 })
        .expect_err("zoom above OSM max_zoom must be rejected");
    assert!(matches!(err, MapError::InvalidInput(_)));
}

#[test]
fn clamp_zoom_stays_within_provider_range() {
    assert_eq!(OSM.clamp_zoom(25.0), 19.0);
    assert_eq!(OSM.clamp_zoom(10.0), 10.0);
    assert_eq!(OSM.clamp_zoom(-2.0), 0.0);
    assert_eq!(OSM.clamp_zoom(f64::NAN), 0.0);
}

#[test]
fn custom_providers_use_their_own_template_and_max_zoom() {
    let custom = TileProvider {
        id: "local",
        url_template: "asset:/tiles/{z}/{x}/{y}.png",
        max_zoom: 4,
        attribution: "Local tiles",
    };
    assert_eq!(
        custom.tile_url(TileCoord { z: 4, x: 3, y: 1 }).expect("tile"),
        "asset:/tiles/4/3/1.png"
    );
    assert!(custom.tile_url(TileCoord { z: 5, x: 0, y: 0 }).is_err());
}
