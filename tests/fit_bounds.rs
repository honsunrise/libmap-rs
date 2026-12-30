//! Integration tests for `libmap_rs::fit_bounds` (bounds framing, padding, validation).

use libmap_rs::{FIT_BOUNDS_MAX_ZOOM, LngLat, MapError, ViewportSize, fit_bounds, lng_lat_to_screen};

fn project(point: LngLat, camera: libmap_rs::MapCamera, viewport: ViewportSize) -> (f64, f64) {
    let screen = lng_lat_to_screen(point, camera.center, camera.zoom, viewport).expect("project");
    (screen.x, screen.y)
}

#[test]
fn single_point_centers_on_it_and_uses_the_default_max_zoom() {
    let point = LngLat::new(2.35, 46.61);
    let viewport = ViewportSize::new(512, 384).expect("viewport");
    let camera = fit_bounds(&[point], viewport, 0.0).expect("fit single point");
    assert!((camera.center.lng - point.lng).abs() < 1e-9);
    assert!((camera.center.lat - point.lat).abs() < 1e-9);
    assert_eq!(camera.zoom, FIT_BOUNDS_MAX_ZOOM);
}

#[test]
fn bounds_fit_inside_the_padded_viewport_without_clipping() {
    let points = [
        LngLat::new(-4.5, 42.0),
        LngLat::new(8.2, 51.1),
        LngLat::new(2.35, 46.61),
    ];
    let viewport = ViewportSize::new(800, 600).expect("viewport");
    let padding = 40.0;
    let camera = fit_bounds(&points, viewport, padding).expect("fit bounds");

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for point in points {
        let (x, y) = project(point, camera, viewport);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    assert!(min_x >= padding - 1e-6, "west edge inside padding: {min_x}");
    assert!(max_x <= 800.0 - padding + 1e-6, "east edge inside padding: {max_x}");
    assert!(min_y >= padding - 1e-6, "north edge inside padding: {min_y}");
    assert!(max_y <= 600.0 - padding + 1e-6, "south edge inside padding: {max_y}");
    // The tighter axis (latitude span here) should touch the padded edge within 1 px.
    let touches = (min_y - padding).abs() < 1.0
        || (max_y - (600.0 - padding)).abs() < 1.0
        || (min_x - padding).abs() < 1.0
        || (max_x - (800.0 - padding)).abs() < 1.0;
    assert!(touches, "fit_bounds should fill the tighter axis");
}

#[test]
fn padding_shrinks_the_zoom_and_large_padding_is_rejected() {
    let points = [LngLat::new(2.0, 46.0), LngLat::new(4.0, 48.0)];
    let viewport = ViewportSize::new(512, 512).expect("viewport");
    let tight = fit_bounds(&points, viewport, 0.0).expect("no padding");
    let padded = fit_bounds(&points, viewport, 64.0).expect("padded");
    assert!(padded.zoom < tight.zoom);

    assert!(matches!(fit_bounds(&points, viewport, 256.0), Err(MapError::InvalidInput(_))));
    assert!(matches!(fit_bounds(&points, viewport, -1.0), Err(MapError::InvalidInput(_))));
    assert!(matches!(
        fit_bounds(&points, viewport, f64::NAN),
        Err(MapError::InvalidInput(_))
    ));
}

#[test]
fn empty_or_non_finite_points_are_rejected() {
    let viewport = ViewportSize::new(256, 256).expect("viewport");
    assert!(matches!(fit_bounds(&[], viewport, 0.0), Err(MapError::InvalidInput(_))));
    assert!(matches!(
        fit_bounds(&[LngLat::new(f64::NAN, 0.0)], viewport, 0.0),
        Err(MapError::InvalidInput(_))
    ));
    assert!(matches!(
        fit_bounds(&[LngLat::new(0.0, f64::INFINITY)], viewport, 0.0),
        Err(MapError::InvalidInput(_))
    ));
}
