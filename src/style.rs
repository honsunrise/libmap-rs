//! Colour, opacity, width, and marker ramps for ancestry-style maps (Genio parity).

/// Paternal edge base colour (RGB) before generation lightening.
pub const PATERNAL_EDGE_RGB: [u8; 3] = [37, 99, 160];
/// Maternal edge base colour (RGB) before generation lightening.
pub const MATERNAL_EDGE_RGB: [u8; 3] = [199, 52, 113];
/// Root/source person marker colour.
pub const ROOT_MARKER_COLOR: &str = "#E74C3C";
/// Non-root person marker colour.
pub const PERSON_MARKER_COLOR: &str = "#4A90D9";
/// Root/source person marker diameter in logical pixels.
pub const ROOT_MARKER_SIZE_PX: f32 = 16.0;
/// Non-root person marker diameter in logical pixels.
pub const PERSON_MARKER_SIZE_PX: f32 = 10.0;

/// Fraction by which an edge colour is mixed toward white for `generation`
/// (`0.12` when unknown, otherwise `min(0.45, generation * 0.12)`).
pub fn edge_lighten(generation: Option<u32>) -> f32 {
    match generation {
        None => 0.12,
        Some(generation) => (generation as f32 * 0.12).min(0.45),
    }
}

/// RGB colour for an ancestry edge, lightened toward white by generation
/// (Genio's `rampColor`).
pub fn edge_color(paternal: bool, generation: Option<u32>) -> String {
    let base = if paternal {
        PATERNAL_EDGE_RGB
    } else {
        MATERNAL_EDGE_RGB
    };
    let t = f64::from(edge_lighten(generation));
    let mix = |channel: u8| -> u8 {
        let channel = f64::from(channel);
        (channel + (255.0 - channel) * t).round().clamp(0.0, 255.0) as u8
    };
    format!("rgb({}, {}, {})", mix(base[0]), mix(base[1]), mix(base[2]))
}

/// Stroke opacity for an ancestry edge: `0.95` when the generation is unknown,
/// otherwise `clamp(0.95 - generation * 0.06, 0.8, 0.95)` (Genio's `rampOpacity`).
pub fn edge_opacity(generation: Option<u32>) -> f32 {
    match generation {
        None => 0.95,
        Some(generation) => (0.95 - generation as f32 * 0.06).clamp(0.8, 0.95),
    }
}

/// Stroke width in logical points for an ancestry edge: `5.0` when the generation
/// is unknown, otherwise `max(3.5, 5.0 - generation * 0.35)` (Genio's `rampWeight`).
pub fn edge_width(generation: Option<u32>) -> f32 {
    match generation {
        None => 5.0,
        Some(generation) => (5.0 - generation as f32 * 0.35).max(3.5),
    }
}

/// CSS `rgba(r, g, b, a)` colour for an ancestry edge, combining [`edge_color`]
/// with [`edge_opacity`] so it can be passed straight to `MapPolyline.color`.
pub fn edge_rgba_color(paternal: bool, generation: Option<u32>) -> String {
    let rgb = edge_color(paternal, generation);
    let inner = rgb.trim_start_matches("rgb(").trim_end_matches(')');
    format!("rgba({inner}, {:.2})", edge_opacity(generation))
}

/// Marker colour and diameter in logical pixels for a person node: the root uses
/// [`ROOT_MARKER_COLOR`] at [`ROOT_MARKER_SIZE_PX`], everyone else
/// [`PERSON_MARKER_COLOR`] at [`PERSON_MARKER_SIZE_PX`].
pub fn person_style(is_root: bool) -> (&'static str, f32) {
    if is_root {
        (ROOT_MARKER_COLOR, ROOT_MARKER_SIZE_PX)
    } else {
        (PERSON_MARKER_COLOR, PERSON_MARKER_SIZE_PX)
    }
}
