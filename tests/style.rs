//! Integration tests for `libmap_rs::style` ancestry-map ramps.

use libmap_rs::parse_css_color;
use libmap_rs::style::{
    MATERNAL_EDGE_RGB, PATERNAL_EDGE_RGB, PERSON_MARKER_COLOR, PERSON_MARKER_SIZE_PX, ROOT_MARKER_COLOR,
    ROOT_MARKER_SIZE_PX, edge_color, edge_lighten, edge_opacity, edge_rgba_color, edge_width, person_style,
};

#[test]
fn edge_colors_lighten_paternal_and_maternal_bases_by_generation() {
    assert_eq!(PATERNAL_EDGE_RGB, [37, 99, 160]);
    assert_eq!(MATERNAL_EDGE_RGB, [199, 52, 113]);

    assert_eq!(edge_color(true, Some(0)), "rgb(37, 99, 160)");
    assert_eq!(edge_color(false, Some(0)), "rgb(199, 52, 113)");
    assert_eq!(edge_color(true, None), "rgb(63, 118, 171)");
    assert_eq!(edge_color(false, None), "rgb(206, 76, 130)");
    assert_eq!(edge_color(true, Some(10)), "rgb(135, 169, 203)");
    assert_eq!(edge_color(false, Some(10)), "rgb(224, 143, 177)");
}

#[test]
fn edge_lighten_opacity_and_width_follow_genio_ramps() {
    assert_eq!(edge_lighten(None), 0.12);
    assert_eq!(edge_lighten(Some(0)), 0.0);
    assert!((edge_lighten(Some(2)) - 0.24).abs() < 1e-6);
    assert_eq!(edge_lighten(Some(10)), 0.45);

    assert_eq!(edge_opacity(None), 0.95);
    assert_eq!(edge_opacity(Some(0)), 0.95);
    assert!((edge_opacity(Some(1)) - 0.89).abs() < 1e-6);
    assert_eq!(edge_opacity(Some(10)), 0.8);

    assert_eq!(edge_width(None), 5.0);
    assert_eq!(edge_width(Some(0)), 5.0);
    assert!((edge_width(Some(2)) - 4.3).abs() < 1e-6);
    assert_eq!(edge_width(Some(10)), 3.5);
}

#[test]
fn edge_rgba_color_is_a_valid_css_color_carrying_the_opacity() {
    assert_eq!(edge_rgba_color(true, None), "rgba(63, 118, 171, 0.95)");
    let parsed = parse_css_color(&edge_rgba_color(false, Some(4))).expect("parse rgba");
    assert!(parsed[3] > 150 && parsed[3] < 255);
}

#[test]
fn person_style_marks_the_root_differently() {
    assert_eq!(person_style(true), (ROOT_MARKER_COLOR, ROOT_MARKER_SIZE_PX));
    assert_eq!(person_style(false), (PERSON_MARKER_COLOR, PERSON_MARKER_SIZE_PX));
    assert_eq!(person_style(true).0, "#E74C3C");
    assert_eq!(person_style(false).0, "#4A90D9");
    assert_eq!(person_style(true).1, 16.0);
    assert_eq!(person_style(false).1, 10.0);
    assert_eq!(parse_css_color(ROOT_MARKER_COLOR).expect("root color"), [231, 76, 60, 255]);
    assert_eq!(parse_css_color(PERSON_MARKER_COLOR).expect("person color"), [74, 144, 217, 255]);
}
