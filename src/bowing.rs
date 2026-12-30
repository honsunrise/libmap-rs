//! Quadratic Bezier edge bowing so overlapping graph edges fan apart.
//!
//! Port of Genio's map curve helpers: edges sharing an endpoint accumulate a
//! perpendicular bow in [`BOW_STEP`] increments for every earlier edge that sits
//! within [`OVERLAP_EPS`] degrees of them, capped at [`BOW_MAX`], and each edge is
//! expanded into a [`CURVE_SEGMENTS`]-segment quadratic Bezier polyline.

use crate::types::{LngLat, MapPolyline};

/// Endpoint and segment proximity threshold in degrees (Genio's `OVERLAP_EPS`).
pub const OVERLAP_EPS: f64 = 4e-4;
/// Bow added per overlapping earlier edge in degrees (Genio's `BOW_STEP`).
pub const BOW_STEP: f64 = 1.8e-4;
/// Maximum bow magnitude in degrees (Genio's `BOW_MAX`).
pub const BOW_MAX: f64 = 1.2e-3;
/// Quadratic Bezier sample count per bowed edge (21 points including both ends).
pub const CURVE_SEGMENTS: usize = 20;

fn near(a: LngLat, b: LngLat) -> bool {
    (a.lat - b.lat).abs() < OVERLAP_EPS && (a.lng - b.lng).abs() < OVERLAP_EPS
}

fn shares_endpoints(a1: LngLat, a2: LngLat, b1: LngLat, b2: LngLat) -> bool {
    near(a1, b1) || near(a1, b2) || near(a2, b1) || near(a2, b2)
}

fn point_segment_distance(p: LngLat, a: LngLat, b: LngLat) -> f64 {
    let abx = b.lng - a.lng;
    let aby = b.lat - a.lat;
    let apx = p.lng - a.lng;
    let apy = p.lat - a.lat;
    let d = abx * abx + aby * aby;
    let t = if d > 0.0 {
        ((apx * abx + apy * aby) / d).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.lng - (a.lng + t * abx)).hypot(p.lat - (a.lat + t * aby))
}

fn segment_distance(p1: LngLat, p2: LngLat, q1: LngLat, q2: LngLat) -> f64 {
    point_segment_distance(p1, q1, q2)
        .min(point_segment_distance(p2, q1, q2))
        .min(point_segment_distance(q1, p1, p2))
        .min(point_segment_distance(q2, p1, p2))
}

/// Computes the quadratic Bezier bow offset (in degrees) per edge.
///
/// For each edge, every earlier edge that shares an endpoint and lies within
/// [`OVERLAP_EPS`] degrees adds [`BOW_STEP`], saturating at [`BOW_MAX`]. The first
/// edge of an overlap group therefore stays straight and later edges fan out.
pub fn compute_bows(edges: &[(LngLat, LngLat)]) -> Vec<f64> {
    let mut bows = vec![0.0; edges.len()];
    for (i, (a1, a2)) in edges.iter().enumerate() {
        let mut boost = 0.0;
        for (b1, b2) in &edges[..i] {
            if !shares_endpoints(*a1, *a2, *b1, *b2) {
                continue;
            }
            if segment_distance(*a1, *a2, *b1, *b2) < OVERLAP_EPS {
                boost += BOW_STEP;
            }
        }
        bows[i] = boost.min(BOW_MAX);
    }
    bows
}

/// Samples the quadratic Bezier curve from `a` to `b` whose control point sits
/// perpendicular to the segment midpoint at `bow_deg` degrees.
pub fn curve_points(a: LngLat, b: LngLat, bow_deg: f64) -> Vec<LngLat> {
    curve_points_with_segments(a, b, bow_deg, CURVE_SEGMENTS)
}

/// [`curve_points`] with an explicit number of Bezier segments.
pub fn curve_points_with_segments(a: LngLat, b: LngLat, bow_deg: f64, segments: usize) -> Vec<LngLat> {
    let dlat = b.lat - a.lat;
    let dlon = b.lng - a.lng;
    let len = dlat.hypot(dlon);
    let len = if len == 0.0 { 1e-9 } else { len };
    let px = -dlon / len;
    let py = dlat / len;
    let mid = LngLat::new((a.lng + b.lng) / 2.0 + px * bow_deg, (a.lat + b.lat) / 2.0 + py * bow_deg);
    let segments = segments.max(1);
    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f64 / segments as f64;
        let mt = 1.0 - t;
        points.push(LngLat::new(
            mt * mt * a.lng + 2.0 * mt * t * mid.lng + t * t * b.lng,
            mt * mt * a.lat + 2.0 * mt * t * mid.lat + t * t * b.lat,
        ));
    }
    points
}

/// Expands straight edge polylines into bowed [`CURVE_SEGMENTS`]-segment polylines.
///
/// Each input polyline is treated as an edge between its first and last point;
/// `id`, `color`, and `width` are preserved, and polylines with fewer than two
/// points are returned unchanged. The result is deterministic for a given input
/// order and can be rendered as-is by the straight-segment polyline renderer.
pub fn bow_polylines(edges: &[MapPolyline]) -> Vec<MapPolyline> {
    let endpoints: Vec<Option<(LngLat, LngLat)>> = edges
        .iter()
        .map(|edge| match (edge.points.first(), edge.points.last()) {
            (Some(a), Some(b)) if edge.points.len() >= 2 => Some((*a, *b)),
            _ => None,
        })
        .collect();
    let edge_pairs: Vec<(LngLat, LngLat)> = endpoints.iter().filter_map(|pair| *pair).collect();
    let mut bows = compute_bows(&edge_pairs).into_iter();
    edges
        .iter()
        .zip(endpoints)
        .map(|(edge, pair)| {
            let Some((a, b)) = pair else {
                return edge.clone();
            };
            let bow = bows.next().unwrap_or(0.0);
            MapPolyline {
                id: edge.id.clone(),
                points: curve_points(a, b, bow),
                color: edge.color.clone(),
                width: edge.width,
            }
        })
        .collect()
}
