//! Pure-Rust integration tests for `libmap-rs` (zero `nsh-core` dependency).

use std::collections::HashSet;
use std::sync::Arc;

use libmap_rs::{
    DEFAULT_BACKGROUND_RGBA, DEFAULT_GRID_RGBA, DEFAULT_MARKER_RGBA, DEFAULT_POLYLINE_RGBA, DecodedTile,
    GeoJsonDocument, LngLat, MAX_MERCATOR_LAT, MAX_VIEWPORT_PIXELS, MapCamera, MapError, MapMarker,
    MapPolyline, ScreenPoint, TileCache, TileCoord, ViewportSize, composite_map_rgba,
    composite_map_rgba_isolated, expand_tile_url, hit_test_markers, lng_lat_to_screen, lng_lat_to_tile,
    pan_center, parse_css_color, screen_to_lng_lat, visible_tiles, wrap_lng,
};

#[test]
fn portable_raster_pipeline_compiles_and_renders_on_native_and_wasm32() {
    let vp = ViewportSize::new(256, 256).expect("valid viewport");
    let cam = MapCamera {
        center: LngLat::new(0.0, 0.0),
        zoom: 1.0,
        bearing: None,
        pitch: None,
    };

    let center_screen = lng_lat_to_screen(cam.center, cam.center, cam.zoom, vp).expect("project");
    assert!((center_screen.x - 128.0).abs() < 1e-6);
    assert!((center_screen.y - 128.0).abs() < 1e-6);
    let roundtrip = screen_to_lng_lat(center_screen, cam.center, cam.zoom, vp).expect("unproject");
    assert!(roundtrip.lng.abs() < 1e-6 && roundtrip.lat.abs() < 1e-6);

    let placements = visible_tiles(cam.center, cam.zoom, vp).expect("visible tiles");
    assert!(!placements.is_empty());

    let tile_rgba = [20u8, 80, 140, 255];
    let tile = DecodedTile {
        width: 4,
        height: 4,
        rgba: Arc::from(tile_rgba.repeat(16)),
    };
    let mut cache = TileCache::new(4, None).with_max_bytes(4096);
    cache
        .try_insert("tile://0".to_owned(), tile.clone(), None)
        .expect("insert portable tile");
    assert!(cache.get("tile://0").is_some());

    let gj = GeoJsonDocument::parse(
        r##"{"type":"Feature","properties":{"fill":"#00ff00","fill-opacity":1,"stroke":"transparent"},"geometry":{"type":"Polygon","coordinates":[[[-20,-20],[20,-20],[20,20],[-20,20],[-20,-20]]]}}"##,
    )
    .expect("parse portable geojson");
    let markers = vec![MapMarker {
        id: "origin".to_owned(),
        position: LngLat::new(0.0, 0.0),
        title: None,
        color: Some("#ff0000".to_owned()),
        size: None,
    }];
    let lines = vec![MapPolyline {
        id: "edge".to_owned(),
        points: vec![LngLat::new(-180.0, -10.0), LngLat::new(180.0, 10.0)],
        color: Some("#0000ff".to_owned()),
        width: Some(4.0),
    }];

    let tile_pairs: Vec<_> = placements.into_iter().map(|p| (p, tile.clone())).collect();
    let rgba =
        composite_map_rgba(vp, cam, &tile_pairs, Some(&gj), &lines, &markers, [0, 0, 0, 255], [0, 0, 0, 0])
            .expect("composite portable raster");
    assert_eq!(rgba.len(), 256 * 256 * 4);
    assert_eq!(&rgba[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4], &[255, 255, 255, 255]);

    let hit = hit_test_markers(ScreenPoint::new(128.0, 128.0), &markers, cam, vp, 14.0)
        .expect("hit test")
        .expect("marker hit");
    assert_eq!(hit.id, "origin");
}

#[test]
fn mercator_projection_round_trip_poles_dateline_and_pan() {
    let vp = ViewportSize::new(800, 600).unwrap();
    let samples = [
        LngLat::new(0.0, 0.0),
        LngLat::new(-122.4194, 37.7749),
        LngLat::new(139.6917, 35.6895),
        LngLat::new(-73.9857, 40.7484),
        LngLat::new(179.5, -45.0),
    ];

    for center in samples {
        for zoom in [1.0, 5.5, 14.25] {
            let screen = lng_lat_to_screen(center, center, zoom, vp).unwrap();
            assert!((screen.x - 400.0).abs() < 1e-6);
            assert!((screen.y - 300.0).abs() < 1e-6);

            let offset = ScreenPoint::new(512.0, 210.0);
            let round_geo = screen_to_lng_lat(offset, center, zoom, vp).unwrap();
            let round_screen = lng_lat_to_screen(round_geo, center, zoom, vp).unwrap();
            assert!((round_screen.x - offset.x).abs() < 1e-4);
            assert!((round_screen.y - offset.y).abs() < 1e-4);
        }
    }

    let north = screen_to_lng_lat(
        ScreenPoint::new(128.0, 0.0),
        LngLat::new(0.0, 0.0),
        0.0,
        ViewportSize::new(256, 256).unwrap(),
    )
    .unwrap();
    assert!((north.lat - MAX_MERCATOR_LAT).abs() < 1e-6);

    let south = screen_to_lng_lat(
        ScreenPoint::new(128.0, 256.0),
        LngLat::new(0.0, 0.0),
        0.0,
        ViewportSize::new(256, 256).unwrap(),
    )
    .unwrap();
    assert!((south.lat + MAX_MERCATOR_LAT).abs() < 1e-6);

    let tile_pos = lng_lat_to_tile(LngLat::new(181.0, 0.0), 2).unwrap();
    let tile_wrapped = lng_lat_to_tile(LngLat::new(-179.0, 0.0), 2).unwrap();
    assert_eq!(tile_pos, tile_wrapped);

    let panned = pan_center(LngLat::new(0.0, 0.0), 1.0, 64.0, 0.0).unwrap();
    assert!(panned.lng < 0.0);

    let east_edge = 180.0_f64.next_down();
    assert_eq!(wrap_lng(east_edge).unwrap(), east_edge);
    assert!(visible_tiles(LngLat::new(0.0, 0.0), 1.0, ViewportSize { width: 0, height: 10 }).is_err());
}

#[test]
fn css_color_parsing_and_geojson_validation() {
    assert_eq!(parse_css_color("#ef4444").unwrap(), DEFAULT_MARKER_RGBA);
    assert_eq!(parse_css_color("#2563eb").unwrap(), DEFAULT_POLYLINE_RGBA);
    assert_eq!(parse_css_color("red").unwrap(), [255, 0, 0, 255]);
    assert_eq!(parse_css_color("grey").unwrap(), [128, 128, 128, 255]);
    assert_eq!(parse_css_color("darkslategrey").unwrap(), [47, 79, 79, 255]);
    assert_eq!(parse_css_color("rebeccapurple").unwrap(), [102, 51, 153, 255]);
    assert_eq!(parse_css_color("transparent").unwrap(), [0, 0, 0, 0]);
    assert_eq!(parse_css_color("rgb(255, 0, 0, 0.25)").unwrap(), [255, 0, 0, 64]);
    assert_eq!(parse_css_color("hsl(0, 100%, 50%, 0.5)").unwrap(), [255, 0, 0, 128]);
    assert!(matches!(parse_css_color(""), Err(MapError::InvalidInput(_))));
    assert!(matches!(parse_css_color("not-a-color"), Err(MapError::InvalidInput(_))));

    let raw = r##"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "poly-1",
                "properties": { "stroke": "#1d4ed8", "fill": "#22c55e", "fill-opacity": 1.0 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]
                    ]]
                }
            },
            {
                "type": "Feature",
                "properties": { "stroke": "#f97316", "stroke-width": 4.0 },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
                }
            },
            {
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": [0.0, 0.0] }
            }
        ]
    }"##;

    let doc = GeoJsonDocument::parse(raw).unwrap();
    assert_eq!(doc.features.len(), 3);
    assert_eq!(doc.geometry_count(), 3);

    assert!(matches!(
        GeoJsonDocument::parse(r#"{"type":"Polygon","coordinates":[]}"#),
        Err(MapError::InvalidGeoJson(_))
    ));
    assert!(matches!(
        GeoJsonDocument::parse(r#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1]]]}"#),
        Err(MapError::InvalidGeoJson(_))
    ));
    assert!(matches!(
        GeoJsonDocument::parse(r#"{"type":"Feature","properties":{}}"#),
        Err(MapError::InvalidGeoJson(_))
    ));
}

#[test]
fn antimeridian_compositing_viewport_bounds_and_tile_cache_budget() {
    let vp = ViewportSize::new(512, 256).unwrap();
    let cam = MapCamera {
        center: LngLat::new(0.0, 0.0),
        zoom: 1.0,
        bearing: None,
        pitch: None,
    };
    let line = MapPolyline {
        id: "dateline".to_owned(),
        points: vec![LngLat::new(179.0, 0.0), LngLat::new(-179.0, 0.0)],
        color: Some("#ff0000".to_owned()),
        width: Some(6.0),
    };
    let rgba = composite_map_rgba(vp, cam, &[], None, &[line], &[], [0, 0, 0, 255], [0, 0, 0, 255]).unwrap();
    assert_eq!(&rgba[(128 * 512 + 256) * 4..(128 * 512 + 256) * 4 + 4], &[0, 0, 0, 255]);
    assert_eq!(rgba[(128 * 512 + 511) * 4], 255);
    assert_eq!(rgba[(128 * 512) * 4], 255);

    // Invalid viewport sizes and oversized dimensions are cleanly rejected.
    assert!(ViewportSize::new(0, 100).is_err());
    assert!(ViewportSize::new(MAX_VIEWPORT_PIXELS as u32, 2).is_err());

    // Isolated compositor retains healthy overlays when a sibling overlay is invalid.
    let bad_and_good = vec![
        MapMarker {
            id: "bad".to_owned(),
            position: LngLat::new(0.0, 0.0),
            title: None,
            color: Some("not-a-color".to_owned()),
            size: None,
        },
        MapMarker {
            id: "good".to_owned(),
            position: LngLat::new(0.0, 0.0),
            title: None,
            color: Some("lime".to_owned()),
            size: None,
        },
    ];
    let (iso_rgba, errs) = composite_map_rgba_isolated(
        ViewportSize::new(64, 64).unwrap(),
        cam,
        &[],
        None,
        &[],
        &bad_and_good,
        DEFAULT_BACKGROUND_RGBA,
        DEFAULT_GRID_RGBA,
    )
    .unwrap();
    assert_eq!(iso_rgba.len(), 64 * 64 * 4);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].0, "marker:bad");

    // TileCache budget failure must never evict existing unpinned entries.
    let mut cache = TileCache::new(8, None).with_max_bytes(256);
    let small = DecodedTile {
        width: 4,
        height: 4,
        rgba: Arc::from(vec![1u8; 64]),
    };
    let big = DecodedTile {
        width: 16,
        height: 16,
        rgba: Arc::from(vec![2u8; 1024]),
    };
    cache
        .try_insert("tile://pinned".to_owned(), small.clone(), None)
        .unwrap();
    cache
        .try_insert("tile://unpinned".to_owned(), small, None)
        .unwrap();
    cache.set_pinned(HashSet::from(["tile://pinned".to_owned()]));
    assert!(cache.try_insert("tile://too-big".to_owned(), big, None).is_err());
    assert!(cache.get("tile://unpinned").is_some());

    // URL expansion handles {z}/{x}/{y}/{s} and rejects unsupported schemes.
    let expanded =
        expand_tile_url("https://{s}.tile.example/{z}/{x}/{y}.png", TileCoord { z: 3, x: 1, y: 2 }).unwrap();
    assert_eq!(expanded, "https://a.tile.example/3/1/2.png");
    assert!(matches!(
        expand_tile_url("ftp://example/{z}/{x}/{y}.png", TileCoord { z: 0, x: 0, y: 0 }),
        Err(MapError::InvalidInput(_))
    ));
}

#[cfg(not(target_arch = "wasm32"))]
mod native_core {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use image::codecs::png::PngEncoder;
    use image::{ImageEncoder, RgbaImage};
    use libmap_rs::{
        MAX_TILE_BYTES, MapError, TileCache, decode_tile_bytes, fetch_http_tile, read_bounded_file,
        read_contained_asset_from_dirs,
    };

    fn encode_solid_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut img = RgbaImage::new(width, height);
        for px in img.pixels_mut() {
            *px = image::Rgba(rgba);
        }
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(&img, width, height, image::ExtendedColorType::Rgba8)
            .expect("PNG encode must succeed");
        out
    }

    #[test]
    fn decode_tile_bytes_bounds_and_disk_cache_roundtrip() {
        let png_ok = encode_solid_png(16, 16, [10, 20, 30, 255]);
        let tile = decode_tile_bytes("http://127.0.0.1/ok.png", &png_ok).unwrap();
        assert_eq!(tile.width, 16);
        assert_eq!(tile.height, 16);
        assert_eq!(&tile.rgba[0..4], &[10, 20, 30, 255]);

        let png_huge = encode_solid_png(1025, 16, [0, 0, 0, 255]);
        assert!(matches!(
            decode_tile_bytes("http://127.0.0.1/huge.png", &png_huge),
            Err(MapError::TileFetch { .. })
        ));

        let dir = tempfile::tempdir().unwrap();
        let mut writer_cache = TileCache::new(4, Some(dir.path().to_path_buf()));
        writer_cache
            .try_insert("https://tile.example/0/0/0.png".to_owned(), tile.clone(), Some(&png_ok))
            .unwrap();
        let data_url = writer_cache
            .get_data_url("https://tile.example/0/0/0.png")
            .unwrap();
        assert!(data_url.starts_with("data:image/png;base64,"));

        let mut reader_cache = TileCache::new(4, Some(dir.path().to_path_buf()));
        let reloaded = reader_cache.get("https://tile.example/0/0/0.png").unwrap();
        assert_eq!(reloaded, tile);
    }

    #[test]
    fn bounded_file_and_contained_asset_reads() {
        let dir = tempfile::tempdir().unwrap();
        let root_a = dir.path().join("a");
        let root_b = dir.path().join("b");
        std::fs::create_dir_all(root_a.join("tiles")).unwrap();
        std::fs::create_dir_all(root_b.join("tiles")).unwrap();

        let png = encode_solid_png(4, 4, [1, 2, 3, 255]);
        std::fs::write(root_b.join("tiles/0.png"), &png).unwrap();

        let read_back = read_contained_asset_from_dirs(
            &[root_a.clone(), root_b.clone()],
            "tiles/0.png",
            "asset:/tiles/0.png",
        )
        .unwrap();
        assert_eq!(read_back, png);

        let escape_err =
            read_contained_asset_from_dirs(&[root_a, root_b], "../secret.png", "asset:/../secret.png")
                .unwrap_err();
        assert!(matches!(escape_err, MapError::AccessDenied { permission: "fs", .. }));

        let oversized = dir.path().join("huge.bin");
        std::fs::write(&oversized, vec![0u8; MAX_TILE_BYTES + 1]).unwrap();
        let size_err = read_bounded_file(&oversized, "file:///huge.bin").unwrap_err();
        assert!(matches!(size_err, MapError::TileFetch { .. }));
    }

    #[test]
    fn fetch_http_tile_handles_relative_redirect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let png = encode_solid_png(8, 8, [44, 88, 132, 255]);

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_ok() {
                            loop {
                                let mut line = String::new();
                                match reader.read_line(&mut line) {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) if line == "\r\n" || line == "\n" => break,
                                    Ok(_) => {},
                                }
                            }
                            if req_line.starts_with("GET /redirect ") {
                                let resp = "HTTP/1.1 302 Found\r\nLocation: /final.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(resp.as_bytes());
                            } else if req_line.starts_with("GET /final.png ") {
                                let header = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    png.len()
                                );
                                let _ = stream.write_all(header.as_bytes());
                                let _ = stream.write_all(&png);
                            }
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    },
                    Err(_) => break,
                }
            }
        });

        let (tile, raw) = fetch_http_tile(&format!("http://{addr}/redirect"), 3_000).unwrap();
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();

        assert_eq!(tile.width, 8);
        assert_eq!(tile.height, 8);
        assert_eq!(&tile.rgba[0..4], &[44, 88, 132, 255]);
        assert!(!raw.is_empty());
    }
}
