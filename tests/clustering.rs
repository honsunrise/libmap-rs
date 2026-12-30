//! Integration tests for `libmap_rs::cluster` (grid clustering, zoom switch, jitter, perf budget).

use std::time::Instant;

use libmap_rs::cluster::{
    ClusterOptions, DEFAULT_CLUSTER_DEG, DEFAULT_CLUSTER_MIN_ZOOM, JITTER_EPS_DEG, MapCluster, MarkerLayer,
    cluster_markers, jitter_position, marker_layer,
};
use libmap_rs::{LngLat, MapError, MapMarker};

fn marker(id: &str, lng: f64, lat: f64) -> MapMarker {
    MapMarker {
        id: id.to_owned(),
        position: LngLat::new(lng, lat),
        title: None,
        color: None,
    }
}

#[test]
fn bucket_grid_uses_genio_cell_size_centroid_and_order() {
    let markers = vec![
        marker("a", 2.30, 46.60),
        marker("b", 2.35, 46.62),
        marker("c", 2.90, 46.60),
        marker("d", 3.50, 47.10),
    ];
    let clusters = cluster_markers(&markers, DEFAULT_CLUSTER_DEG).expect("cluster");
    // 2.30/0.3 = 7.67 -> 8, 2.35/0.3 = 7.83 -> 8, 46.60/0.3 = 155.33 -> 155, 46.62/0.3 = 155.4 -> 155
    // 2.90/0.3 = 9.67 -> 10, 3.50/0.3 = 11.67 -> 12
    assert_eq!(clusters.len(), 3);
    assert_eq!(clusters[0].id, "cluster:155:8");
    assert_eq!(clusters[0].count, 2);
    assert_eq!(clusters[0].marker_ids, vec!["a".to_owned(), "b".to_owned()]);
    assert!((clusters[0].position.lng - 2.325).abs() < 1e-12);
    assert!((clusters[0].position.lat - 46.61).abs() < 1e-12);
    assert_eq!(clusters[1].id, "cluster:155:10");
    assert_eq!(clusters[1].marker_ids, vec!["c".to_owned()]);
    assert_eq!(clusters[2].id, "cluster:157:12");
    assert_eq!(clusters[2].marker_ids, vec!["d".to_owned()]);
}

#[test]
fn grid_cell_boundaries_round_like_javascript_math_round() {
    // 0.15 / 0.3 = 0.5 -> JS Math.round(0.5) = 1 (Rust f64::round also 1);
    // -0.15 / 0.3 = -0.5 -> JS Math.round(-0.5) = -0 (0), Rust f64::round would give -1.
    let markers = vec![marker("pos-half", 0.15, 0.15), marker("neg-half", -0.15, -0.15)];
    let clusters = cluster_markers(&markers, DEFAULT_CLUSTER_DEG).expect("cluster");
    assert_eq!(clusters.len(), 2);
    assert_eq!(clusters[0].id, "cluster:1:1");
    assert_eq!(clusters[1].id, "cluster:0:0");
}

#[test]
fn marker_layer_switches_from_clusters_to_individual_at_min_zoom() {
    let markers = vec![marker("a", 2.30, 46.60), marker("b", 2.35, 46.62)];
    let options = ClusterOptions::default();
    assert_eq!(options.cluster_deg, DEFAULT_CLUSTER_DEG);
    assert_eq!(options.min_zoom, DEFAULT_CLUSTER_MIN_ZOOM);

    match marker_layer(&markers, 7.99, options).expect("below threshold") {
        MarkerLayer::Clustered(clusters) => {
            assert_eq!(clusters.len(), 1);
            assert_eq!(clusters[0].count, 2);
        },
        MarkerLayer::Individual(_) => panic!("zoom below min_zoom must cluster"),
    }
    match marker_layer(&markers, 8.0, options).expect("at threshold") {
        MarkerLayer::Individual(individual) => assert_eq!(individual, markers),
        MarkerLayer::Clustered(_) => panic!("zoom at min_zoom must render individual markers"),
    }
}

#[test]
fn clustering_is_deterministic_and_validates_options() {
    let markers: Vec<MapMarker> = (0..64)
        .map(|i| marker(&format!("m{i}"), 2.0 + f64::from(i) * 0.07, 46.0 + f64::from(i) * 0.05))
        .collect();
    let first = cluster_markers(&markers, 0.3).expect("first pass");
    let second = cluster_markers(&markers, 0.3).expect("second pass");
    assert_eq!(first, second);
    let total: usize = first.iter().map(|c: &MapCluster| c.count).sum();
    assert_eq!(total, markers.len());

    assert!(matches!(cluster_markers(&markers, 0.0), Err(MapError::InvalidInput(_))));
    assert!(matches!(cluster_markers(&markers, f64::NAN), Err(MapError::InvalidInput(_))));
    assert!(matches!(
        marker_layer(&markers, f64::INFINITY, ClusterOptions::default()),
        Err(MapError::InvalidInput(_))
    ));
    assert!(ClusterOptions::new(0.3, f64::NAN).is_err());
}

#[test]
fn jitter_is_deterministic_bounded_and_skips_origin_sentinel() {
    let origin = LngLat::new(0.0, 0.0);
    assert_eq!(jitter_position("anything", origin), origin);

    let base = LngLat::new(2.35, 46.61);
    let first = jitter_position("person-42", base);
    let again = jitter_position("person-42", base);
    assert_eq!(first, again);
    assert!((first.lng - base.lng).abs() <= JITTER_EPS_DEG);
    assert!((first.lat - base.lat).abs() <= JITTER_EPS_DEG);
    assert!(first != base, "a non-origin marker is nudged off its exact spot");

    let other = jitter_position("person-43", base);
    assert_ne!(first, other, "distinct ids get distinct offsets");

    // Distinct ids sharing a location no longer sit on the same coordinate.
    assert!(
        (first.lng - other.lng).abs() > 0.0 || (first.lat - other.lat).abs() > 0.0,
        "coincident markers fan apart"
    );
}

#[test]
fn clusters_5000_pins_within_budget() {
    let markers: Vec<MapMarker> = (0..5_000)
        .map(|i| {
            let idx = f64::from(i);
            marker(
                &format!("p{i}"),
                -4.5 + (idx * 0.618_033_9).fract() * 9.0,
                42.0 + (idx * 0.381_966).fract() * 9.0,
            )
        })
        .collect();

    // Warm up so the timed pass measures the clustering itself, not first-touch allocation.
    let clusters = cluster_markers(&markers, DEFAULT_CLUSTER_DEG).expect("cluster 5k pins");
    assert_eq!(clusters.iter().map(|c| c.count).sum::<usize>(), 5_000);

    let started = Instant::now();
    let timed = cluster_markers(&markers, DEFAULT_CLUSTER_DEG).expect("timed cluster 5k pins");
    let elapsed = started.elapsed();
    assert_eq!(timed, clusters);

    // Debug builds are ~10x slower than release; keep a generous ceiling that still catches O(n^2).
    assert!(
        elapsed.as_millis() < 250,
        "clustering 5,000 pins took {elapsed:?}, expected well under 250 ms"
    );
}
