//! Deterministic grid marker clustering and same-coordinate jitter.
//!
//! The bucketing matches the Genio map screen: markers are grouped into
//! `cluster_deg` degree cells while the camera is below `min_zoom`, each cluster
//! sits at the arithmetic mean of its members, and coincident markers can be
//! nudged by a deterministic hash-derived offset so they do not stack pixel-perfect.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use serde::{Deserialize, Serialize};

use crate::error::MapError;
use crate::types::{LngLat, MapMarker};

/// Default clustering cell size in degrees (Genio's `CLUSTER_DEG`).
pub const DEFAULT_CLUSTER_DEG: f64 = 0.3;
/// Default zoom at which individual markers replace clusters (Genio's `ZOOM_INDIVIDUAL`).
pub const DEFAULT_CLUSTER_MIN_ZOOM: f64 = 8.0;
/// Deterministic jitter amplitude in degrees applied to coincident markers (~30 m).
pub const JITTER_EPS_DEG: f64 = 0.00035;

/// Clustering configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterOptions {
    /// Grid cell size in degrees (`> 0`).
    pub cluster_deg: f64,
    /// Zoom level at and above which markers render individually.
    pub min_zoom: f64,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            cluster_deg: DEFAULT_CLUSTER_DEG,
            min_zoom: DEFAULT_CLUSTER_MIN_ZOOM,
        }
    }
}

impl ClusterOptions {
    /// Validates `cluster_deg` (finite, `> 0`) and `min_zoom` (finite).
    pub fn new(cluster_deg: f64, min_zoom: f64) -> Result<Self, MapError> {
        if !cluster_deg.is_finite() || cluster_deg <= 0.0 {
            return Err(MapError::InvalidInput(format!(
                "cluster_deg must be finite and positive, got {cluster_deg}"
            )));
        }
        if !min_zoom.is_finite() {
            return Err(MapError::InvalidInput(format!("min_zoom must be finite, got {min_zoom}")));
        }
        Ok(Self {
            cluster_deg,
            min_zoom,
        })
    }
}

/// A grid cell of markers collapsed into one map position.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::element::JsObject))]
pub struct MapCluster {
    /// Deterministic cell identifier (`cluster:<lat_cell>:<lng_cell>`).
    pub id: String,
    /// Arithmetic mean of the member marker positions.
    pub position: LngLat,
    /// Number of member markers.
    pub count: usize,
    /// Member marker ids in input order.
    pub marker_ids: Vec<String>,
}

/// Marker layer selection for the current zoom level.
#[derive(Clone, Debug, PartialEq)]
pub enum MarkerLayer {
    /// Markers rendered individually (`zoom >= min_zoom`).
    Individual(Vec<MapMarker>),
    /// Markers collapsed into grid clusters (`zoom < min_zoom`).
    Clustered(Vec<MapCluster>),
}

/// Rounds half toward positive infinity, matching JavaScript `Math.round`.
fn js_round(value: f64) -> i64 {
    (value + 0.5).floor() as i64
}

fn cluster_with_options(markers: &[MapMarker], options: ClusterOptions) -> Vec<MapCluster> {
    struct Bucket {
        lat_sum: f64,
        lng_sum: f64,
        ids: Vec<String>,
    }

    let mut order: Vec<(i64, i64)> = Vec::new();
    let mut buckets: HashMap<(i64, i64), Bucket> = HashMap::new();
    for marker in markers {
        let lat_cell = js_round(marker.position.lat / options.cluster_deg);
        let lng_cell = js_round(marker.position.lng / options.cluster_deg);
        let key = (lat_cell, lng_cell);
        let bucket = match buckets.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                order.push(key);
                entry.insert(Bucket {
                    lat_sum: 0.0,
                    lng_sum: 0.0,
                    ids: Vec::new(),
                })
            },
        };
        bucket.lat_sum += marker.position.lat;
        bucket.lng_sum += marker.position.lng;
        bucket.ids.push(marker.id.clone());
    }

    order
        .into_iter()
        .filter_map(|key| buckets.remove(&key).map(|bucket| (key, bucket)))
        .map(|((lat_cell, lng_cell), bucket)| {
            let count = bucket.ids.len() as f64;
            MapCluster {
                id: format!("cluster:{lat_cell}:{lng_cell}"),
                position: LngLat::new(bucket.lng_sum / count, bucket.lat_sum / count),
                count: bucket.ids.len(),
                marker_ids: bucket.ids,
            }
        })
        .collect()
}

/// Collapses `markers` into `cluster_deg` degree grid cells at the mean of each cell.
///
/// Clusters are returned in first-seen order and their ids and positions are
/// deterministic for a given input order.
pub fn cluster_markers(markers: &[MapMarker], cluster_deg: f64) -> Result<Vec<MapCluster>, MapError> {
    let options = ClusterOptions::new(cluster_deg, DEFAULT_CLUSTER_MIN_ZOOM)?;
    Ok(cluster_with_options(markers, options))
}

/// Selects the marker layer for `zoom`: individual markers at or above
/// `options.min_zoom`, grid clusters below it.
pub fn marker_layer(
    markers: &[MapMarker],
    zoom: f64,
    options: ClusterOptions,
) -> Result<MarkerLayer, MapError> {
    if !zoom.is_finite() {
        return Err(MapError::InvalidInput(format!("zoom must be finite, got {zoom}")));
    }
    let options = ClusterOptions::new(options.cluster_deg, options.min_zoom)?;
    if zoom >= options.min_zoom {
        Ok(MarkerLayer::Individual(markers.to_vec()))
    } else {
        Ok(MarkerLayer::Clustered(cluster_with_options(markers, options)))
    }
}

/// Deterministically nudges a coordinate by up to [`JITTER_EPS_DEG`] based on `id`.
///
/// The `(0.0, 0.0)` sentinel is returned unchanged, matching Genio's behaviour of
/// leaving unlocated nodes untouched.
pub fn jitter_position(id: &str, position: LngLat) -> LngLat {
    if position.lat == 0.0 && position.lng == 0.0 {
        return position;
    }
    // FNV-1a 64-bit, the same hash Genio uses to derive the offset.
    let mut hash: u64 = 1_469_598_103_934_665_603;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    let a = ((hash & 0xffff) as f64 / f64::from(u16::MAX) - 0.5) * 2.0;
    let b = (((hash >> 16) & 0xffff) as f64 / f64::from(u16::MAX) - 0.5) * 2.0;
    LngLat::new(position.lng + b * JITTER_EPS_DEG, position.lat + a * JITTER_EPS_DEG)
}
