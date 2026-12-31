//! iOS, Mac Catalyst, and macOS `NativeView` adapter for [`nsh_map`](https://docs.rs/nsh-map).

use nsh_core::element::{Registry, native_components, native_module};

#[native_module("nsh-map-apple")]
fn native(_registry: &mut Registry) {}

#[native_components(ios)]
fn ios_components(components: &nsh_platform_ios::Components) {
    register_components(components);
}

#[native_components(macos)]
fn macos_components(components: &nsh_platform_macos::Components) {
    register_components(components);
}

#[cfg(any(target_os = "ios", target_os = "macos"))]
mod mapview;

#[cfg(target_os = "macos")]
mod mapkit;

#[cfg(any(target_os = "ios", target_os = "macos"))]
use std::rc::Rc;

#[cfg(target_os = "ios")]
pub use nsh_platform_ios as platform;
#[cfg(target_os = "macos")]
pub use nsh_platform_macos as platform;

/// Creates the `nsh-map.mapview` native component factory.
#[cfg(any(target_os = "ios", target_os = "macos"))]
pub fn factory() -> platform::ComponentFactory {
    Rc::new(|context| Box::new(mapview::AppleMapView::new(context)))
}

/// Creates the `nsh-map.mapkit` (MKMapView) native component factory.
#[cfg(target_os = "macos")]
pub fn mapkit_factory() -> platform::ComponentFactory {
    Rc::new(|context| Box::new(mapkit::MapKitMapView::new(context)))
}

/// Registers `nsh-map.mapview` (and the macOS `nsh-map.mapkit` host) with an `AppView`.
#[cfg(any(target_os = "ios", target_os = "macos"))]
pub fn register(app: &platform::AppView) {
    app.register_component(nsh_map::COMPONENT_NAME, factory());
    #[cfg(target_os = "macos")]
    app.register_component(nsh_map::MAPKIT_COMPONENT_NAME, mapkit_factory());
}

/// Registers `nsh-map.mapview` (and the macOS `nsh-map.mapkit` host) on a platform component registry.
#[cfg(any(target_os = "ios", target_os = "macos"))]
pub fn register_components(components: &platform::Components) {
    components.register(nsh_map::COMPONENT_NAME, factory());
    #[cfg(target_os = "macos")]
    components.register(nsh_map::MAPKIT_COMPONENT_NAME, mapkit_factory());
}
