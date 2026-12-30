//! Integration tests for `MapMarker.size` scaling in the raster compositor and hit testing.

use libmap_rs::{
    LngLat, MapCamera, MapError, MapMarker, ScreenPoint, ViewportSize, composite_map_rgba,
    composite_map_rgba_isolated, hit_test_markers,
};

fn camera() -> MapCamera {
    MapCamera {
        center: LngLat::new(10.0, 10.0),
        zoom: 4.0,
        bearing: None,
        pitch: None,
    }
}

fn marker_with_size(size: Option<f32>) -> MapMarker {
    MapMarker {
        id: "p".to_owned(),
        position: LngLat::new(10.0, 10.0),
        title: None,
        color: Some("#ff0000".to_owned()),
        size,
    }
}

fn composite(marker: &MapMarker) -> Vec<u8> {
    let viewport = ViewportSize::new(64, 64).expect("viewport");
    composite_map_rgba(
        viewport,
        camera(),
        &[],
        None,
        &[],
        std::slice::from_ref(marker),
        [0, 0, 0, 255],
        [0, 0, 0, 0],
    )
    .expect("composite")
}

fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let idx = (y * 64 + x) * 4;
    [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
}

#[test]
fn marker_size_scales_the_pin_around_the_viewport_center() {
    let default = composite(&marker_with_size(None));
    let large = composite(&marker_with_size(Some(36.0)));
    let small = composite(&marker_with_size(Some(9.0)));

    // Default 18 px pin: the coloured body stops at radius 7, so +10 px is background.
    assert_eq!(pixel(&default, 32 + 10, 32), [0, 0, 0, 255]);
    // 36 px pin: the coloured body reaches radius 14, so +10 px is marker red.
    assert_eq!(pixel(&large, 32 + 10, 32), [255, 0, 0, 255]);
    // 9 px pin: the body only reaches radius 3.5, so +5 px is background.
    assert_eq!(pixel(&small, 32 + 5, 32), [0, 0, 0, 255]);
    assert_eq!(pixel(&small, 32, 32), [255, 255, 255, 255]);
}

#[test]
fn invalid_marker_sizes_are_rejected() {
    let viewport = ViewportSize::new(64, 64).expect("viewport");
    for bad in [0.0_f32, -4.0, f32::NAN, f32::INFINITY, 1000.0] {
        let marker = marker_with_size(Some(bad));
        let err = composite_map_rgba(
            viewport,
            camera(),
            &[],
            None,
            &[],
            std::slice::from_ref(&marker),
            [0, 0, 0, 255],
            [0, 0, 0, 0],
        )
        .expect_err("invalid size must fail the raster composite");
        assert!(matches!(err, MapError::InvalidInput(_)));

        let (_, errors) = composite_map_rgba_isolated(
            viewport,
            camera(),
            &[],
            None,
            &[],
            std::slice::from_ref(&marker),
            [0, 0, 0, 255],
            [0, 0, 0, 0],
        )
        .expect("isolated composite");
        assert!(
            errors.iter().any(|(key, _)| key == "marker:p"),
            "isolated composite should report the bad marker: {errors:?}"
        );
    }
}

#[test]
fn hit_testing_respects_marker_size() {
    let viewport = ViewportSize::new(64, 64).expect("viewport");
    let base_radius = 14.0;
    let probe = ScreenPoint::new(32.0 + 20.0, 32.0);

    let default = vec![marker_with_size(None)];
    assert!(
        hit_test_markers(probe, &default, camera(), viewport, base_radius)
            .expect("hit test")
            .is_none()
    );

    let large = vec![marker_with_size(Some(48.0))];
    let hit = hit_test_markers(probe, &large, camera(), viewport, base_radius)
        .expect("hit test")
        .expect("large marker should be hit at 20 px");
    assert_eq!(hit.id, "p");
}
