//! MapKit-backed map host (`nsh-map.mapkit`) using `MKMapView`.
//!
//! The pure conversions from `nsh-map` types to MapKit inputs (camera <-> region span,
//! marker colour parsing) live in [`convert`] so they can be unit-tested without
//! instantiating AppKit views. The host mounts an `MKMapView` in the container view,
//! adds `MKPointAnnotation` pins and `MKPolyline` overlays with diff-based updates,
//! optionally layers an `MKTileOverlay` for OSM-style raster tiles, and forwards
//! region/selection callbacks to NSH events.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;

use nsh_core::JsonValue;
use nsh_map::{
    LngLat, MAPKIT_MAX_ZOOM, MARKER_PRESS_EVENT, MapCamera, MapMarker, MapPolyline, REGION_CHANGE_EVENT,
    clamp_lat, clamp_zoom, wrap_lng,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AllocAnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{NSColor, NSView};
use objc2_core_location::CLLocationCoordinate2D;
use objc2_foundation::{NSObject, NSObjectProtocol, NSRect, NSString};
use objc2_map_kit::{
    MKAnnotation, MKAnnotationView, MKCoordinateRegion, MKCoordinateSpan, MKMapType, MKMapView,
    MKMapViewDelegate, MKMarkerAnnotationView, MKOverlay, MKOverlayRenderer, MKPointAnnotation, MKPolyline,
    MKPolylineRenderer, MKTileOverlay, MKTileOverlayRenderer,
};

use crate::platform::{ComponentContext, NativeComponent};

const AUTORESIZING_FLEXIBLE: usize = 2 | 16;

/// Pure conversions between `nsh-map` types and MapKit inputs.
pub mod convert {
    use nsh_map::MapError;

    use super::MapMarker;

    /// Latitude/longitude span (degrees) covering a Web Mercator viewport of `width` x
    /// `height` points at `zoom`, centered on `center_lat`.
    ///
    /// Latitude spans are scaled by `cos(latitude)` because Web Mercator stretches
    /// latitudes away from the equator.
    pub fn span_for_camera(center_lat: f64, zoom: f64, width: f64, height: f64) -> (f64, f64) {
        let world = 256.0 * 2.0_f64.powf(zoom.clamp(0.0, 22.0));
        let degrees_per_px = 360.0 / world;
        let lng = (degrees_per_px * width.max(1.0)).clamp(1e-6, 360.0);
        let cos = center_lat.to_radians().cos().abs().max(0.05);
        let lat = (degrees_per_px * height.max(1.0) * cos).clamp(1e-6, 180.0);
        (lat, lng)
    }

    /// Web Mercator zoom equivalent to a MapKit region span over a `width` x `height` viewport.
    pub fn zoom_for_span(center_lat: f64, lat_span: f64, lng_span: f64, width: f64, height: f64) -> f64 {
        let lng = lng_span.max(1e-9);
        let lat = lat_span.max(1e-9);
        let cos = center_lat.to_radians().cos().abs().max(0.05);
        let z_lng = (360.0 / (lng / width.max(1.0) * 256.0)).log2();
        let z_lat = (360.0 / (lat / (height.max(1.0) * cos) * 256.0)).log2();
        z_lng.min(z_lat).clamp(0.0, 22.0)
    }

    /// Parses a marker's CSS colour literal into straight RGBA8, defaulting to the
    /// compositor's red pin colour when the marker has no colour.
    pub fn marker_rgba(marker: &MapMarker) -> Result<[u8; 4], MapError> {
        match marker.color.as_deref() {
            Some(color) => nsh_map::parse_css_color(color),
            None => Ok([239, 68, 68, 255]),
        }
    }
}

fn rgba_color(rgba: [u8; 4]) -> Retained<NSColor> {
    let channel = |value: u8| f64::from(value) / 255.0;
    NSColor::colorWithSRGBRed_green_blue_alpha(
        channel(rgba[0]),
        channel(rgba[1]),
        channel(rgba[2]),
        channel(rgba[3]),
    )
}

struct MapKitState {
    context: ComponentContext,
    alive: Cell<bool>,
    annotations: RefCell<HashMap<String, (Retained<MKPointAnnotation>, MapMarker)>>,
    polylines: RefCell<HashMap<String, (Retained<MKPolyline>, MapPolyline)>>,
    polyline_styles: RefCell<HashMap<usize, ([u8; 4], f64)>>,
    tile_overlay: RefCell<Option<Retained<MKTileOverlay>>>,
    tile_template: RefCell<Option<String>>,
    last_camera: RefCell<Option<MapCamera>>,
    viewport: Cell<Option<(f64, f64)>>,
}

fn object_ptr<T: ?Sized>(object: &T) -> usize {
    (object as *const T).cast::<()>() as usize
}

/// Whether two cameras are the same within the precision MapKit round-trips through a region.
fn camera_matches(left: &MapCamera, right: &MapCamera) -> bool {
    (left.zoom - right.zoom).abs() < 1e-6
        && (left.center.lng - right.center.lng).abs() < 1e-9
        && (left.center.lat - right.center.lat).abs() < 1e-9
}

impl MapKitState {
    fn marker_for_annotation(&self, ptr: usize) -> Option<MapMarker> {
        self.annotations
            .borrow()
            .values()
            .find(|(candidate, _)| object_ptr(&**candidate) == ptr)
            .map(|(_, marker)| marker.clone())
    }

    /// View size used to translate between Web Mercator zoom and a MapKit region span.
    ///
    /// Prefers the measured viewport sent by the TSX component and falls back to the map's own
    /// bounds when the host has not reported a viewport yet.
    fn viewport(&self, map: &MKMapView) -> (f64, f64) {
        if let Some(viewport) = self.viewport.get() {
            return viewport;
        }
        let bounds = map.bounds();
        let width = bounds.size.width;
        let height = bounds.size.height;
        if width > 1.0 && height > 1.0 {
            (width, height)
        } else {
            (512.0, 384.0)
        }
    }

    /// The camera MapKit actually reports for the map view's current region.
    fn accepted_camera(&self, map: &MKMapView) -> MapCamera {
        // SAFETY: valid MKMapView region accessor call on the main thread.
        let region = unsafe { map.region() };
        let (width, height) = self.viewport(map);
        let zoom = convert::zoom_for_span(
            region.center.latitude,
            region.span.latitudeDelta,
            region.span.longitudeDelta,
            width,
            height,
        );
        MapCamera {
            center: LngLat::new(
                wrap_lng(region.center.longitude).unwrap_or(0.0),
                clamp_lat(region.center.latitude).unwrap_or(0.0),
            ),
            zoom: clamp_zoom(zoom).unwrap_or(2.0),
            bearing: None,
            pitch: None,
        }
    }

    fn emit_camera(&self, camera: MapCamera) {
        if !self.alive.get() {
            return;
        }
        if let Ok(value) = serde_json::to_value(camera) {
            self.context.emit(REGION_CHANGE_EVENT, value);
        }
    }

    fn apply_camera(&self, map: &MKMapView, camera: MapCamera) {
        if self.last_camera.borrow().as_ref() == Some(&camera) {
            return;
        }
        let (width, height) = self.viewport(map);
        let zoom = camera.zoom.clamp(0.0, MAPKIT_MAX_ZOOM);
        let (lat_span, lng_span) = convert::span_for_camera(camera.center.lat, zoom, width, height);
        let region = MKCoordinateRegion {
            center: CLLocationCoordinate2D {
                latitude: camera.center.lat,
                longitude: camera.center.lng,
            },
            span: MKCoordinateSpan {
                latitudeDelta: lat_span,
                longitudeDelta: lng_span,
            },
        };
        // SAFETY: Valid main-thread MKMapView region update.
        unsafe { map.setRegion_animated(region, false) };
        // Only record what MapKit accepted: if it silently clamps the region (zoom limit or
        // world bounds) the host must report the accepted camera instead of echoing the
        // requested one.
        let accepted = self.accepted_camera(map);
        *self.last_camera.borrow_mut() = Some(accepted);
        if !camera_matches(&accepted, &camera) {
            self.emit_camera(accepted);
        }
    }

    fn emit_region_change(&self, map: &MKMapView) {
        if !self.alive.get() {
            return;
        }
        let camera = self.accepted_camera(map);
        *self.last_camera.borrow_mut() = Some(camera);
        self.emit_camera(camera);
    }

    fn apply_markers(&self, map: &MKMapView, markers: Vec<MapMarker>) {
        let mut removed: Vec<Retained<MKPointAnnotation>> = Vec::new();
        let mut added: Vec<(Retained<MKPointAnnotation>, MapMarker)> = Vec::new();
        let mut moved: Vec<(Retained<MKPointAnnotation>, MapMarker)> = Vec::new();
        {
            let mut annotations = self.annotations.borrow_mut();
            let removed_ids: Vec<String> = annotations
                .keys()
                .filter(|id| !markers.iter().any(|marker| &marker.id == *id))
                .cloned()
                .collect();
            for id in removed_ids {
                if let Some((annotation, _)) = annotations.remove(&id) {
                    removed.push(annotation);
                }
            }
            for marker in markers {
                let existing = annotations
                    .get(&marker.id)
                    .map(|(annotation, current)| (annotation.clone(), current.clone()));
                match existing {
                    Some((annotation, current)) => {
                        if current != marker {
                            annotations.insert(marker.id.clone(), (annotation.clone(), marker.clone()));
                            moved.push((annotation, marker));
                        }
                    },
                    None => {
                        // SAFETY: MKPointAnnotation is created on the main thread.
                        let annotation = unsafe { MKPointAnnotation::new() };
                        annotations.insert(marker.id.clone(), (annotation.clone(), marker.clone()));
                        added.push((annotation, marker));
                    },
                }
            }
        }
        for annotation in removed {
            // SAFETY: `annotation` was added to this map view and is removed on the main thread.
            unsafe { map.removeAnnotation(ProtocolObject::from_ref(&*annotation)) };
        }
        for (annotation, marker) in moved {
            let coordinate = CLLocationCoordinate2D {
                latitude: marker.position.lat,
                longitude: marker.position.lng,
            };
            // SAFETY: valid main-thread annotation mutations.
            unsafe {
                annotation.setCoordinate(coordinate);
                let title = marker.title.as_deref().map(NSString::from_str);
                annotation.setTitle(title.as_deref());
            }
        }
        for (annotation, marker) in added {
            let coordinate = CLLocationCoordinate2D {
                latitude: marker.position.lat,
                longitude: marker.position.lng,
            };
            // SAFETY: valid main-thread annotation mutations.
            unsafe {
                annotation.setCoordinate(coordinate);
                let title = marker.title.as_deref().map(NSString::from_str);
                annotation.setTitle(title.as_deref());
            }
            // SAFETY: the annotation belongs to this map view and is added on the main thread.
            unsafe { map.addAnnotation(ProtocolObject::from_ref(&*annotation)) };
        }
    }

    fn apply_polylines(&self, map: &MKMapView, polylines: Vec<MapPolyline>) {
        let mut removed: Vec<Retained<MKPolyline>> = Vec::new();
        let mut added: Vec<Retained<MKPolyline>> = Vec::new();
        {
            let mut stored = self.polylines.borrow_mut();
            let mut styles = self.polyline_styles.borrow_mut();
            let removed_ids: Vec<String> = stored
                .keys()
                .filter(|id| !polylines.iter().any(|polyline| &polyline.id == *id))
                .cloned()
                .collect();
            for id in removed_ids {
                if let Some((polyline, _)) = stored.remove(&id) {
                    styles.remove(&object_ptr(&*polyline));
                    removed.push(polyline);
                }
            }
            for polyline in polylines {
                let changed = stored
                    .get(&polyline.id)
                    .is_some_and(|(_, existing)| existing != &polyline);
                if changed && let Some((old, _)) = stored.remove(&polyline.id) {
                    styles.remove(&object_ptr(&*old));
                    removed.push(old);
                }
                if stored.contains_key(&polyline.id) || polyline.points.len() < 2 {
                    continue;
                }
                let coordinates: Vec<CLLocationCoordinate2D> = polyline
                    .points
                    .iter()
                    .map(|point| CLLocationCoordinate2D {
                        latitude: point.lat,
                        longitude: point.lng,
                    })
                    .collect();
                let Some(ptr) = NonNull::new(coordinates.as_ptr() as *mut CLLocationCoordinate2D) else {
                    continue;
                };
                // SAFETY: `coordinates` stays alive for the duration of the call and has `len` entries.
                let line = unsafe { MKPolyline::polylineWithCoordinates_count(ptr, coordinates.len()) };
                drop(coordinates);
                let rgba = polyline
                    .color
                    .as_deref()
                    .and_then(|color| nsh_map::parse_css_color(color).ok())
                    .unwrap_or([37, 99, 235, 255]);
                let width = polyline.width.map_or(3.0, |width| f64::from(width).max(0.5));
                styles.insert(object_ptr(&*line), (rgba, width));
                stored.insert(polyline.id.clone(), (line.clone(), polyline));
                added.push(line);
            }
        }
        for old in removed {
            // SAFETY: `old` was added to this map view and is removed on the main thread.
            unsafe { map.removeOverlay(ProtocolObject::from_ref(&*old)) };
        }
        for line in added {
            // SAFETY: valid main-thread overlay registration.
            unsafe { map.addOverlay(ProtocolObject::from_ref(&*line)) };
        }
    }

    fn apply_tile_template(&self, map: &MKMapView, template: Option<String>) {
        let mut stored = self.tile_template.borrow_mut();
        if stored.as_deref() == template.as_deref() {
            return;
        }
        *stored = template.clone();
        drop(stored);
        let old = self.tile_overlay.borrow_mut().take();
        if let Some(old) = old {
            // SAFETY: removes the previous tile overlay on the main thread.
            unsafe { map.removeOverlay(ProtocolObject::from_ref(&*old)) };
        }
        match template {
            Some(template) => {
                let url_template = NSString::from_str(&template);
                // SAFETY: MKTileOverlay is created on the main thread.
                let overlay = unsafe {
                    let overlay =
                        MKTileOverlay::initWithURLTemplate(MKTileOverlay::alloc(), Some(&url_template));
                    overlay.setCanReplaceMapContent(true);
                    overlay
                };
                *self.tile_overlay.borrow_mut() = Some(overlay.clone());
                // SAFETY: valid main-thread overlay registration; the overlay is already
                // recorded so the delegate's `rendererForOverlay:` sees it.
                unsafe { map.addOverlay(ProtocolObject::from_ref(&*overlay)) };
            },
            None => {
                // SAFETY: restores the standard Apple basemap on the main thread.
                #[allow(deprecated)]
                unsafe {
                    map.setMapType(MKMapType::Standard);
                }
            },
        }
    }

    fn annotation_view(
        &self,
        annotation: &ProtocolObject<dyn MKAnnotation>,
    ) -> Option<Retained<MKAnnotationView>> {
        let mtm = MainThreadMarker::new()?;
        // SAFETY: marker views and their configuration belong to the main thread.
        let view = unsafe {
            let view = MKMarkerAnnotationView::new(mtm);
            if let Some(marker) = self.marker_for_annotation(object_ptr(annotation)) {
                if let Ok(rgba) = convert::marker_rgba(&marker) {
                    view.setMarkerTintColor(Some(&rgba_color(rgba)));
                }
                view.setCanShowCallout(true);
            }
            view.setAnnotation(Some(annotation));
            view
        };
        Some(Retained::into_super(view))
    }

    fn marker_pressed(&self, view: &MKAnnotationView) {
        if !self.alive.get() {
            return;
        }
        // SAFETY: reads the annotation attached to a live annotation view.
        let Some(annotation) = (unsafe { view.annotation() }) else {
            return;
        };
        if let Some(marker) = self.marker_for_annotation(object_ptr(&*annotation)) {
            self.context.emit(
                MARKER_PRESS_EVENT,
                serde_json::json!({
                    "id": marker.id,
                    "position": { "lng": marker.position.lng, "lat": marker.position.lat }
                }),
            );
        }
    }

    fn overlay_renderer(&self, overlay: &ProtocolObject<dyn MKOverlay>) -> Retained<MKOverlayRenderer> {
        let ptr = object_ptr(overlay);
        let tile = self.tile_overlay.borrow().clone();
        if let Some(tile) = tile
            && object_ptr(&*tile) == ptr
        {
            // SAFETY: `tile` is the MKTileOverlay backing this overlay.
            let renderer =
                unsafe { MKTileOverlayRenderer::initWithTileOverlay(MKTileOverlayRenderer::alloc(), &tile) };
            return Retained::into_super(renderer);
        }
        if let Some((polyline, rgba, width)) = self.polyline_style(ptr) {
            // SAFETY: `polyline` is the MKPolyline backing this overlay.
            let renderer = unsafe {
                let renderer = MKPolylineRenderer::initWithPolyline(MKPolylineRenderer::alloc(), &polyline);
                renderer.setStrokeColor(Some(&rgba_color(rgba)));
                renderer.setLineWidth(width);
                renderer
            };
            return Retained::into_super(Retained::into_super(renderer));
        }
        // SAFETY: fallback renderer for unknown overlay kinds.
        let overlay_ref: &ProtocolObject<dyn MKOverlay> = overlay;
        unsafe { MKOverlayRenderer::initWithOverlay(MKOverlayRenderer::alloc(), overlay_ref) }
    }

    fn polyline_style(&self, ptr: usize) -> Option<(Retained<MKPolyline>, [u8; 4], f64)> {
        let (rgba, width) = self.polyline_styles.borrow().get(&ptr).copied()?;
        let polyline = self
            .polylines
            .borrow()
            .values()
            .find(|(candidate, _)| object_ptr(&**candidate) == ptr)
            .map(|(candidate, _)| candidate.clone())?;
        Some((polyline, rgba, width))
    }
}

struct DelegateIvars {
    state: Rc<MapKitState>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DelegateIvars]
    #[name = "NshMapKitDelegate"]
    struct MapKitDelegate;

    unsafe impl NSObjectProtocol for MapKitDelegate {}

    unsafe impl MKMapViewDelegate for MapKitDelegate {
        #[unsafe(method(mapView:regionDidChangeAnimated:))]
        fn region_did_change(&self, map_view: &MKMapView, _animated: bool) {
            self.ivars().state.emit_region_change(map_view);
        }

        #[unsafe(method_id(mapView:viewForAnnotation:))]
        fn view_for_annotation(
            &self,
            _map_view: &MKMapView,
            annotation: &ProtocolObject<dyn MKAnnotation>,
        ) -> Option<Retained<MKAnnotationView>> {
            self.ivars().state.annotation_view(annotation)
        }

        #[unsafe(method(mapView:didSelectAnnotationView:))]
        fn did_select_annotation_view(&self, _map_view: &MKMapView, view: &MKAnnotationView) {
            self.ivars().state.marker_pressed(view);
        }

        #[unsafe(method_id(mapView:rendererForOverlay:))]
        fn renderer_for_overlay(
            &self,
            _map_view: &MKMapView,
            overlay: &ProtocolObject<dyn MKOverlay>,
        ) -> Retained<MKOverlayRenderer> {
            self.ivars().state.overlay_renderer(overlay)
        }
    }
);

impl MapKitDelegate {
    fn new(mtm: MainThreadMarker, state: Rc<MapKitState>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(DelegateIvars { state });
        // SAFETY: NSObject designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

pub(crate) struct MapKitMapView {
    container: Retained<NSView>,
    map: Retained<MKMapView>,
    state: Rc<MapKitState>,
    _delegate: Retained<MapKitDelegate>,
}

impl MapKitMapView {
    pub(crate) fn new(context: ComponentContext) -> Self {
        let mtm = MainThreadMarker::new().expect("MapKitMapView must be constructed on the main thread");
        let frame = NSRect::default();
        // SAFETY: valid main-thread AppKit view allocation.
        let container: Retained<NSView> = unsafe { msg_send![NSView::alloc(mtm), initWithFrame: frame] };
        // SAFETY: valid main-thread MapKit view allocation.
        let map = unsafe { MKMapView::new(mtm) };
        let state = Rc::new(MapKitState {
            context,
            alive: Cell::new(true),
            annotations: RefCell::new(HashMap::new()),
            polylines: RefCell::new(HashMap::new()),
            polyline_styles: RefCell::new(HashMap::new()),
            tile_overlay: RefCell::new(None),
            tile_template: RefCell::new(None),
            last_camera: RefCell::new(None),
            viewport: Cell::new(None),
        });
        let delegate = MapKitDelegate::new(mtm, Rc::clone(&state));
        // SAFETY: main-thread MKMapView configuration and subview registration.
        unsafe {
            map.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
            let _: () = msg_send![&*map, setAutoresizingMask: AUTORESIZING_FLEXIBLE];
            let _: () = msg_send![&*container, addSubview: &*map];
        }
        Self {
            container,
            map,
            state,
            _delegate: delegate,
        }
    }
}

impl Drop for MapKitMapView {
    fn drop(&mut self) {
        self.state.alive.set(false);
        // SAFETY: clears the delegate reference on drop.
        unsafe { self.map.setDelegate(None) };
    }
}

impl NativeComponent for MapKitMapView {
    fn view(&self) -> Retained<NSView> {
        self.container.clone()
    }

    fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
        match name {
            "camera" => {
                if let Some(value) = value
                    && let Ok(camera) = serde_json::from_value::<MapCamera>(value.clone())
                {
                    let camera = MapCamera {
                        center: LngLat::new(
                            nsh_map::wrap_lng(camera.center.lng).unwrap_or(0.0),
                            nsh_map::clamp_lat(camera.center.lat).unwrap_or(0.0),
                        ),
                        zoom: nsh_map::clamp_zoom(camera.zoom).unwrap_or(2.0),
                        bearing: None,
                        pitch: None,
                    };
                    self.state.apply_camera(&self.map, camera);
                }
            },
            "tileUrlTemplate" => {
                let template = value
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|template| !template.is_empty())
                    .map(str::to_owned);
                self.state.apply_tile_template(&self.map, template);
            },
            "markers" => {
                let markers: Vec<MapMarker> = value
                    .and_then(|value| serde_json::from_value(value.clone()).ok())
                    .unwrap_or_default();
                self.state.apply_markers(&self.map, markers);
            },
            "polylines" => {
                let polylines: Vec<MapPolyline> = value
                    .and_then(|value| serde_json::from_value(value.clone()).ok())
                    .unwrap_or_default();
                self.state.apply_polylines(&self.map, polylines);
            },
            "interactive" => {
                let interactive = value.and_then(JsonValue::as_bool).unwrap_or(true);
                // SAFETY: valid main-thread gesture configuration.
                unsafe {
                    self.map.setScrollEnabled(interactive);
                    self.map.setZoomEnabled(interactive);
                    self.map.setRotateEnabled(interactive);
                    self.map.setPitchEnabled(interactive);
                }
            },
            "viewport" => {
                if let Some(value) = value
                    && let (Some(width), Some(height)) = (
                        value.get("width").and_then(JsonValue::as_f64),
                        value.get("height").and_then(JsonValue::as_f64),
                    )
                    && width > 0.0
                    && height > 0.0
                {
                    self.state.viewport.set(Some((width, height)));
                }
            },
            _ => {},
        }
    }

    fn command(&mut self, _name: &str, _args: &JsonValue) {}
}

#[cfg(test)]
mod tests {
    use nsh_map::{LngLat, MapMarker};

    use super::convert::{marker_rgba, span_for_camera, zoom_for_span};

    fn marker(color: Option<&str>) -> MapMarker {
        MapMarker {
            id: "m".to_owned(),
            position: LngLat::new(2.35, 46.61),
            title: None,
            color: color.map(str::to_owned),
        }
    }

    #[test]
    fn region_span_round_trips_through_zoom() {
        for zoom in [2.0_f64, 6.0, 10.5, 15.0] {
            let (lat, lng) = span_for_camera(46.6, zoom, 800.0, 600.0);
            assert!(lat > 0.0 && lng > 0.0);
            let back = zoom_for_span(46.6, lat, lng, 800.0, 600.0);
            assert!((back - zoom).abs() < 1e-6, "zoom {zoom} round-tripped to {back}");
        }
    }

    #[test]
    fn span_shrinks_as_zoom_grows_and_latitude_stretches_equator_span() {
        let (lat_eq, lng_eq) = span_for_camera(0.0, 8.0, 512.0, 512.0);
        let (lat_far, lng_far) = span_for_camera(60.0, 8.0, 512.0, 512.0);
        assert!(lat_far < lat_eq, "higher latitude needs a smaller latitude span");
        assert!((lng_eq - lng_far).abs() < 1e-9);
        let (lat_in, _) = span_for_camera(0.0, 12.0, 512.0, 512.0);
        assert!(lat_in < lat_eq);
    }

    #[test]
    fn marker_color_defaults_and_overrides() {
        assert_eq!(marker_rgba(&marker(None)).expect("default"), [239, 68, 68, 255]);
        assert_eq!(marker_rgba(&marker(Some("#E74C3C"))).expect("hex"), [231, 76, 60, 255]);
        assert!(marker_rgba(&marker(Some("notacolor"))).is_err());
    }
}
