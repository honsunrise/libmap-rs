//! Integration tests for `libmap_rs::bowing` (Bezier sampling, overlap fan-out, edge expansion).

use libmap_rs::bowing::{
    BOW_MAX, BOW_STEP, CURVE_SEGMENTS, OVERLAP_EPS, bow_polylines, compute_bows, curve_points,
    curve_points_with_segments,
};
use libmap_rs::{LngLat, MapPolyline};

#[test]
fn curve_points_without_bow_matches_the_straight_segment() {
    let a = LngLat::new(2.0, 46.0);
    let b = LngLat::new(4.0, 48.0);
    let points = curve_points(a, b, 0.0);
    assert_eq!(points.len(), CURVE_SEGMENTS + 1);
    assert_eq!(points.first().copied(), Some(a));
    assert_eq!(points.last().copied(), Some(b));
    for (i, point) in points.iter().enumerate() {
        let t = i as f64 / CURVE_SEGMENTS as f64;
        assert!((point.lng - (a.lng + (b.lng - a.lng) * t)).abs() < 1e-12);
        assert!((point.lat - (a.lat + (b.lat - a.lat) * t)).abs() < 1e-12);
    }
}

#[test]
fn curve_points_bow_displaces_the_midpoint_perpendicular_to_the_segment() {
    let a = LngLat::new(2.0, 46.0);
    let b = LngLat::new(2.02, 46.0);
    let bow = 0.001;
    let points = curve_points_with_segments(a, b, bow, 2);
    assert_eq!(points.len(), 3);
    assert_eq!(points[0], a);
    assert_eq!(points[2], b);
    // East-west segment: the control point sits one full bow to the west (px = -1)
    // at the chord latitude, and the t = 0.5 Bezier sample lands halfway there.
    assert!((points[1].lng - (2.01 - bow / 2.0)).abs() < 1e-12);
    assert!((points[1].lat - 46.0).abs() < 1e-12);
}

#[test]
fn overlapping_edges_sharing_an_endpoint_fan_apart_in_input_order() {
    let hub = LngLat::new(2.35, 46.61);
    let leaf = LngLat::new(3.10, 47.40);
    let edges = vec![(hub, leaf), (hub, leaf), (hub, leaf), (hub, leaf)];
    let bows = compute_bows(&edges);
    assert_eq!(bows.len(), 4);
    assert_eq!(bows[0], 0.0, "the first edge of an overlap group stays straight");
    assert!((bows[1] - BOW_STEP).abs() < 1e-15);
    assert!((bows[2] - 2.0 * BOW_STEP).abs() < 1e-15);
    assert!((bows[3] - 3.0 * BOW_STEP).abs() < 1e-15);

    let mut many = Vec::new();
    for _ in 0..12 {
        many.push((hub, leaf));
    }
    let capped = compute_bows(&many);
    assert_eq!(capped[0], 0.0);
    assert!((capped[11] - BOW_MAX).abs() < 1e-15, "bows saturate at BOW_MAX");
    assert!(capped.iter().all(|value| *value <= BOW_MAX));
    assert!(capped.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[test]
fn edges_sharing_an_endpoint_near_the_overlap_cell_still_fan() {
    // A reversed edge sharing the hub within OVERLAP_EPS also counts as an overlap.
    let hub = LngLat::new(2.35, 46.61);
    let leaf = LngLat::new(3.10, 47.40);
    let nudged_hub = LngLat::new(2.35 + OVERLAP_EPS * 0.5, 46.61 - OVERLAP_EPS * 0.5);
    let bows = compute_bows(&[(hub, leaf), (nudged_hub, leaf)]);
    assert_eq!(bows[0], 0.0);
    assert!((bows[1] - BOW_STEP).abs() < 1e-15);
}

#[test]
fn edges_without_a_shared_endpoint_are_not_bowed() {
    let bows = compute_bows(&[
        (LngLat::new(2.0, 46.0), LngLat::new(2.1, 46.1)),
        (LngLat::new(5.0, 49.0), LngLat::new(5.1, 49.1)),
        (LngLat::new(5.0, 49.0), LngLat::new(5.2, 49.3)),
    ]);
    assert_eq!(bows, vec![0.0, 0.0, BOW_STEP]);
}

#[test]
fn bow_polylines_expands_edges_preserving_identity_and_endpoints() {
    let hub = LngLat::new(2.35, 46.61);
    let leaf_a = LngLat::new(3.10, 47.40);
    let leaf_b = LngLat::new(1.10, 45.40);
    let edges = vec![
        MapPolyline {
            id: "paternal".to_owned(),
            points: vec![hub, leaf_a],
            color: Some("rgb(37, 99, 160)".to_owned()),
            width: Some(5.0),
        },
        MapPolyline {
            id: "maternal".to_owned(),
            points: vec![hub, leaf_b],
            color: Some("#c73471".to_owned()),
            width: Some(3.5),
        },
    ];
    let bowed = bow_polylines(&edges);
    assert_eq!(bowed.len(), 2);
    for (output, input) in bowed.iter().zip(&edges) {
        assert_eq!(output.id, input.id);
        assert_eq!(output.color, input.color);
        assert_eq!(output.width, input.width);
        assert_eq!(output.points.len(), CURVE_SEGMENTS + 1);
        assert_eq!(output.points.first().copied(), Some(input.points[0]));
        assert_eq!(output.points.last().copied(), Some(input.points[1]));
    }
    // The second edge fans away from the first while keeping the same endpoints.
    let bend = bowed[1]
        .points
        .iter()
        .map(|point| (point.lng - hub.lng).hypot(point.lat - hub.lat))
        .fold(0.0_f64, f64::max);
    assert!(bend > 0.5);
    assert_ne!(bowed[1].points, edges[1].points);
    assert_eq!(bowed[0].points, curve_points(hub, leaf_a, 0.0), "first edge stays straight");

    let single_point = MapPolyline {
        id: "dot".to_owned(),
        points: vec![hub],
        color: None,
        width: None,
    };
    let unchanged = bow_polylines(std::slice::from_ref(&single_point));
    assert_eq!(unchanged, vec![single_point]);
}
