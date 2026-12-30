//! Integration and Headless E2E tests for `nsh-map`.

#[cfg(not(target_arch = "wasm32"))]
mod native_e2e {
    use std::collections::{HashMap, HashSet};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use image::codecs::png::PngEncoder;
    use image::{ImageEncoder, RgbaImage};
    use nsh_core::MountItem;
    use nsh_core::access::{Access, Capabilities, NetworkGrants, TrustedPaths};
    use nsh_core::element::{
        Component, ComponentBuilder, EngineContext, Interactive, JsError, NoEvent, ParentElement, Quotas,
        RefuseConnections, Scope, ScrollEvent, Scrollable, Styled, System, component_ref, declarations, px,
        scroll, signal, text, view,
    };
    use nsh_core::geometry::{Point, Points};
    use nsh_engine::EngineConfig;
    use nsh_map::bridge::{PendingBridgeQueue, build_native_map_html};
    use nsh_map::projection::{lng_lat_to_norm, wrap_lng};
    use nsh_map::{
        DEFAULT_BACKGROUND_RGBA, DEFAULT_GRID_RGBA, DEFAULT_MARKER_RGBA, DEFAULT_POLYLINE_RGBA, DecodedTile,
        GeoJsonDocument, LngLat, MAX_MERCATOR_LAT, MAX_VIEWPORT_PIXELS, Map, MapCamera, MapError, MapMarker,
        MapPolyline, MapRenderMode, MapView, MapViewApi, MapViewEvent, ScreenPoint, TileCoord, ViewportSize,
        authorize_tile_url, composite_map_rgba, decode_tile_bytes, expand_tile_url,
        fetch_tile_bytes_and_decode, hit_test_markers, lng_lat_to_screen, lng_lat_to_tile, map_view,
        native_map_view, registry, screen_to_lng_lat, visible_tiles,
    };

    type CapturedFrame = Arc<Mutex<Option<(u32, u32, Vec<u8>)>>>;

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

    struct LocalTileServer {
        addr: std::net::SocketAddr,
        hits: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl LocalTileServer {
        fn start(tile_rgba: [u8; 4]) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
            listener.set_nonblocking(true).expect("set_nonblocking(true)");
            let addr = listener.local_addr().expect("local_addr");
            let hits = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let png = Arc::new(encode_solid_png(256, 256, tile_rgba));

            let hits_bg = Arc::clone(&hits);
            let stop_bg = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                            let mut req_line = String::new();
                            if reader.read_line(&mut req_line).is_ok() {
                                // Drain headers.
                                loop {
                                    let mut line = String::new();
                                    match reader.read_line(&mut line) {
                                        Ok(0) | Err(_) => break,
                                        Ok(_) if line == "\r\n" || line == "\n" => break,
                                        Ok(_) => {},
                                    }
                                }
                                if req_line.contains("/tiles/") {
                                    hits_bg.fetch_add(1, Ordering::Relaxed);
                                    let header = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png.len()
                                    );
                                    let _ = stream.write_all(header.as_bytes());
                                    let _ = stream.write_all(&png);
                                } else {
                                    let body = b"not found";
                                    let header = format!(
                                        "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body.len()
                                    );
                                    let _ = stream.write_all(header.as_bytes());
                                    let _ = stream.write_all(body);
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

            Self {
                addr,
                hits,
                stop,
                handle: Some(handle),
            }
        }

        fn url_template(&self) -> String {
            format!("http://{}/tiles/{{z}}/{{x}}/{{y}}.png", self.addr)
        }
    }

    impl Drop for LocalTileServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn mercator_projection_round_trip_poles_and_dateline() {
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

                let pts: Point<Points> = round_screen.into();
                assert!((f64::from(pts.x.0) - round_screen.x).abs() < 1e-2);
            }
        }

        // Polar clamp at +/- 85.05112878 deg.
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

        // Dateline wrap: +181 -> -179, -181 -> +179.
        let tile_pos = lng_lat_to_tile(LngLat::new(181.0, 0.0), 2).unwrap();
        let tile_wrapped = lng_lat_to_tile(LngLat::new(-179.0, 0.0), 2).unwrap();
        assert_eq!(tile_pos, tile_wrapped);
    }

    #[test]
    fn geojson_parsing_and_validation() {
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
                        [-10.0, -10.0],
                        [10.0, -10.0],
                        [10.0, 10.0],
                        [-10.0, 10.0],
                        [-10.0, -10.0]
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

        // Invalid GeoJSON is cleanly rejected.
        let bad = GeoJsonDocument::parse(r#"{"type":"Polygon","coordinates":[]}"#);
        assert!(matches!(bad, Err(MapError::InvalidGeoJson(_))));
    }

    #[test]
    fn tile_server_http_fetch_compositing_and_marker_hit_test() {
        let server = LocalTileServer::start([16, 128, 64, 255]);
        let template = server.url_template();
        let vp = ViewportSize::new(256, 256).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());

        let placements = visible_tiles(cam.center, cam.zoom, vp).unwrap();
        assert!(!placements.is_empty());

        let mut tile_pairs = Vec::new();
        for placement in placements {
            let url = expand_tile_url(&template, placement.coord).unwrap();
            let (tile, _) = fetch_tile_bytes_and_decode(&url, &sys, 3_000).unwrap();
            tile_pairs.push((placement, tile));
        }
        assert!(server.hits.load(Ordering::Relaxed) >= 1);

        let markers = vec![MapMarker {
            id: "origin".to_owned(),
            position: LngLat::new(0.0, 0.0),
            title: Some("Origin".to_owned()),
            color: Some("#ef4444".to_owned()),
        }];
        let polylines = vec![MapPolyline {
            id: "line".to_owned(),
            points: vec![LngLat::new(-30.0, 0.0), LngLat::new(30.0, 0.0)],
            color: Some("#2563eb".to_owned()),
            width: Some(4.0),
        }];

        let rgba = composite_map_rgba(
            vp,
            cam,
            &tile_pairs,
            None,
            &polylines,
            &markers,
            DEFAULT_BACKGROUND_RGBA,
            DEFAULT_GRID_RGBA,
        )
        .unwrap();
        assert_eq!(rgba.len(), 256 * 256 * 4);

        // Top-left corner comes from tile background [16, 128, 64, 255].
        assert_eq!(&rgba[0..4], &[16, 128, 64, 255]);

        // Marker body 4px right of center (128+4, 128) is painted red (#ef4444 = [239, 68, 68, 255]).
        let marker_px_idx = (128 * 256 + 132) * 4;
        assert_eq!(rgba[marker_px_idx], 239);
        assert_eq!(rgba[marker_px_idx + 1], 68);
        assert_eq!(rgba[marker_px_idx + 2], 68);
        assert_eq!(rgba[marker_px_idx + 3], 255);

        // Hit-test finds marker at viewport center (128, 128) and misses far corner (10, 10).
        let hit = hit_test_markers(ScreenPoint::new(130.0, 129.0), &markers, cam, vp, 14.0).unwrap();
        assert_eq!(hit.map(|m| m.id.as_str()), Some("origin"));
        let miss = hit_test_markers(ScreenPoint::new(10.0, 10.0), &markers, cam, vp, 14.0).unwrap();
        assert!(miss.is_none());
    }

    #[test]
    fn network_capability_enforcement_allows_granted_and_rejects_ungranted() {
        let (denied_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "network": { "hosts": ["tiles.allowed.example"] }
        }))
        .expect("valid capabilities json");
        let denied_sys = System::new(
            Arc::new(Access {
                declared: denied_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );

        let err = authorize_tile_url("http://127.0.0.1:8080/tiles/0/0/0.png", &denied_sys)
            .expect_err("ungranted host must be rejected");
        assert!(matches!(
            err,
            MapError::AccessDenied {
                permission: "network",
                ..
            }
        ));

        let (allowed_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "network": { "hosts": ["127.0.0.1", "tiles.allowed.example"] }
        }))
        .expect("valid capabilities json");
        let allowed_sys = System::new(
            Arc::new(Access {
                declared: allowed_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );
        assert!(authorize_tile_url("http://127.0.0.1:8080/tiles/0/0/0.png", &allowed_sys).is_ok());

        // Refuse connections hook overrides even unrestricted Access.
        let refused_sys =
            System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_refuse_connections(Some(Arc::new(|target| {
                    nsh_core::element::JsError::Error(format!("blocked in test: {target}"))
                })));
        assert!(matches!(
            authorize_tile_url("https://tile.openstreetmap.org/0/0/0.png", &refused_sys),
            Err(MapError::AccessDenied { .. })
        ));

        let _ = NetworkGrants::default();
        let _ = TileCoord { z: 0, x: 0, y: 0 };
    }

    #[test]
    fn typescript_declarations_include_map_view_and_module() {
        let ts = declarations(&registry(), &[]);
        assert!(ts.contains("MapViewProps"), "missing MapViewProps:\n{ts}");
        assert!(ts.contains("MapViewRef"), "missing MapViewRef:\n{ts}");
        assert!(ts.contains("ScreenPoint"), "missing ScreenPoint:\n{ts}");
        assert!(ts.contains("LngLat"), "missing LngLat:\n{ts}");
        assert!(ts.contains("flyTo"), "missing flyTo:\n{ts}");
        assert!(ts.contains("lngLatToScreen"), "missing lngLatToScreen:\n{ts}");
    }

    struct TestMapApp;

    static HEADLESS_TILE_TEMPLATE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

    impl Component for TestMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let region_status = nsh_core::element::signal("init".to_owned());
            let press_status = nsh_core::element::signal("no-press".to_owned());
            let tile_tpl = HEADLESS_TILE_TEMPLATE.lock().expect("lock tile template").clone();

            view()
                .size_full()
                .flex_col()
                .child(text(move || region_status.get()))
                .child(text(move || press_status.get()))
                .child(
                    view()
                        .px_3()
                        .py_2()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(10.0, 20.0),
                                    zoom: 4.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("FlyTo")),
                )
                .child(
                    view()
                        .px_3()
                        .py_2()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fit_bounds(
                                    vec![LngLat::new(0.0, 0.0), LngLat::new(10.0, 10.0)],
                                    Some(20.0),
                                );
                            }
                        })
                        .child(text("FitAll")),
                )
                .child(
                    view()
                        .px_3()
                        .py_2()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.center_on(LngLat::new(2.0, 46.0), Some(8.0));
                            }
                        })
                        .child(text("CenterOn")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .test_id("test-map")
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .tile_url_template(tile_tpl)
                        .render_width(Some(320))
                        .render_height(Some(240))
                        .w(nsh_core::element::px(320.0))
                        .h(nsh_core::element::px(240.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if let MapViewEvent::RegionChange { camera } = ev {
                                region_status.set(format!(
                                    "region={:.1},{:.1},{:.1}",
                                    camera.center.lng, camera.center.lat, camera.zoom
                                ));
                            }
                        })
                        .on_map_press(move |ev: &MapViewEvent| {
                            if let MapViewEvent::MapPress { position } = ev {
                                press_status.set(format!("press={:.1},{:.1}", position.lng, position.lat));
                            }
                        }),
                )
        }
    }

    #[test]
    fn headless_map_view_e2e_fly_to_and_press() {
        let server = LocalTileServer::start([32, 96, 180, 255]);
        *HEADLESS_TILE_TEMPLATE.lock().expect("lock tile template") = Some(server.url_template());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<TestMapApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        let mut app = nsh_testing::Headless::start(cfg).expect("start headless map app");

        app.wait_for("init").expect("initial render");
        app.wait(Duration::from_millis(120))
            .expect("allow initial tile fetch");
        assert!(
            server.hits.load(Ordering::Relaxed) >= 1,
            "Headless MapView should fetch tiles from local server"
        );

        app.press("FlyTo").expect("press FlyTo button");
        app.wait_for("region=10.0,20.0,4.0")
            .expect("RegionChange event should propagate to UI");

        app.press_at("label:Interactive Map", Point::new(Points(160.0), Points(120.0)))
            .expect("press center of MapView");
        app.wait_for("press=10.0,20.0")
            .expect("MapPress event at viewport center should match camera center");
    }

    #[test]
    fn headless_map_view_e2e_fit_bounds_and_center_on() {
        let server = LocalTileServer::start([32, 96, 180, 255]);
        *HEADLESS_TILE_TEMPLATE.lock().expect("lock tile template") = Some(server.url_template());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<TestMapApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        let mut app = nsh_testing::Headless::start(cfg).expect("start headless map app");

        app.wait_for("init").expect("initial render");

        app.press("FitAll").expect("press FitAll button");
        app.wait_for("region=5.0,5.0,4.8")
            .expect("fit_bounds should frame the two points inside the padded viewport");

        app.press("CenterOn").expect("press CenterOn button");
        app.wait_for("region=2.0,46.0,8.0")
            .expect("center_on should center and raise the zoom to min_zoom");
    }

    #[test]
    fn asset_uri_path_traversal_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let assets_dir = dir.path().join("assets");
        std::fs::create_dir_all(&assets_dir).expect("create assets dir");

        // Place a valid encoded PNG outside `assets/` in the parent temp directory.
        let secret_png = encode_solid_png(4, 4, [255, 0, 255, 255]);
        let secret_path = dir.path().join("secret.png");
        std::fs::write(&secret_path, &secret_png).expect("write secret png");

        // Also place a symlink inside `assets/` pointing outside `assets/`.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret_path, assets_dir.join("escape.png"))
                .expect("create escape symlink");
        }

        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
            .with_asset_base(Some(nsh_core::image::AssetBase::Directory(assets_dir)));

        for bad_url in [
            "asset:/../secret.png",
            "asset:/%2e%2e/secret.png",
            "asset:/..\\secret.png",
        ] {
            let err = nsh_map::fetch_tile_bytes_and_decode(bad_url, &sys, 2_000)
                .expect_err("path traversal asset URI must be denied");
            assert!(
                matches!(err, MapError::AccessDenied { .. }),
                "expected AccessDenied for {bad_url}, got {err:?}"
            );
        }

        #[cfg(unix)]
        {
            let err = nsh_map::fetch_tile_bytes_and_decode("asset:/escape.png", &sys, 2_000)
                .expect_err("symlink escape outside asset directory must be denied");
            assert!(
                matches!(err, MapError::AccessDenied { .. }),
                "expected AccessDenied for symlink escape, got {err:?}"
            );
        }
    }

    #[test]
    fn antimeridian_polyline_and_polygon_wrap_without_prime_meridian_streak() {
        let vp = ViewportSize::new(512, 256).expect("valid viewport");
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
        let poly_json = r##"{
        "type": "Feature",
        "properties": { "stroke": "#00ff00", "stroke-width": 4, "fill": "#00ff0040" },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[178.0, 10.0], [-178.0, 10.0], [-178.0, -10.0], [178.0, -10.0], [178.0, 10.0]]]
        }
    }"##;
        let doc = GeoJsonDocument::parse(poly_json).expect("valid antimeridian polygon");
        let rgba = composite_map_rgba(vp, cam, &[], Some(&doc), &[line], &[], [0, 0, 0, 255], [0, 0, 0, 255])
            .expect("composite");

        let center_idx = (128 * 512 + 256) * 4;
        assert_eq!(
            &rgba[center_idx..center_idx + 4],
            &[0, 0, 0, 255],
            "prime meridian center (0E, 0N) must remain untouched"
        );
        let right_edge_idx = (128 * 512 + 511) * 4;
        assert_eq!(
            rgba[right_edge_idx], 255,
            "antimeridian polyline should reach right viewport edge at +180"
        );
        let left_edge_idx = (128 * 512) * 4;
        assert_eq!(
            rgba[left_edge_idx], 255,
            "antimeridian polyline should wrap onto left viewport edge at -180"
        );
    }

    struct BadGeoJsonApp;

    impl Component for BadGeoJsonApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let err_count = signal(0u32);
            let zoom_sig = signal(2.0f64);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("tile_errs={}", err_count.get())))
                .child(
                    view()
                        .px_3()
                        .py_2()
                        .on_press(move || {
                            zoom_sig.set(3.0);
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.set_zoom(3.0);
                            }
                        })
                        .child(text("ReZoom")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .geojson(Some("{not valid geojson".to_owned()))
                        .mode(MapRenderMode::Raster)
                        .w(px(200.0))
                        .h(px(160.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev
                                && url == "geojson"
                            {
                                err_count.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn malformed_geojson_emits_single_tile_error_across_rerenders() {
        let mut app =
            nsh_testing::Headless::start(EngineConfig::new(nsh_testing::windowed_root::<BadGeoJsonApp>()))
                .expect("start headless bad geojson app");

        app.wait_for("tile_errs=1")
            .expect("initial invalid geojson emits one TileError");
        app.press("ReZoom").expect("press ReZoom button");
        app.wait(Duration::from_millis(80)).expect("allow frame rerender");
        app.wait_for("tile_errs=1")
            .expect("re-rendering must not emit duplicate geojson TileError");
    }

    #[test]
    fn polygon_hole_aligns_across_antimeridian_and_is_invariant_to_ring_rotation() {
        let vp = ViewportSize::new(512, 256).expect("valid viewport");
        let cam = MapCamera {
            center: LngLat::new(-180.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let outer = vec![
            [-20.0, -20.0],
            [20.0, -20.0],
            [20.0, 20.0],
            [-20.0, 20.0],
            [-20.0, -20.0],
        ];
        let inner_base = [[10.0, -10.0], [-10.0, -10.0], [-10.0, 10.0], [10.0, 10.0]];

        let mut reference_rgba: Option<Vec<u8>> = None;
        for rot in 0..inner_base.len() {
            let mut inner = Vec::with_capacity(inner_base.len() + 1);
            for i in 0..inner_base.len() {
                inner.push(inner_base[(rot + i) % inner_base.len()]);
            }
            inner.push(inner[0]);

            let raw = serde_json::json!({
                "type": "Feature",
                "properties": {
                    "fill": "#ff0000",
                    "fill-opacity": 1.0,
                    "stroke": "transparent"
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [outer, inner]
                }
            })
            .to_string();

            let doc = GeoJsonDocument::parse(&raw).expect("valid polygon with hole");
            let rgba = composite_map_rgba(vp, cam, &[], Some(&doc), &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
                .expect("composite");

            let px_at = |x: usize, y: usize| -> [u8; 4] {
                let idx = (y * 512 + x) * 4;
                [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
            };

            assert_eq!(
                px_at(5, 128),
                [0, 0, 0, 255],
                "left-edge hole interior at (5,128) must stay background (rot={rot})"
            );
            assert_eq!(
                px_at(507, 128),
                [0, 0, 0, 255],
                "right-edge hole interior at (507,128) must stay background (rot={rot})"
            );
            assert_eq!(
                px_at(20, 128),
                [255, 0, 0, 255],
                "left-edge outer ring band at (20,128) must be filled (rot={rot})"
            );
            assert_eq!(
                px_at(492, 128),
                [255, 0, 0, 255],
                "right-edge outer ring band at (492,128) must be filled (rot={rot})"
            );

            match &reference_rgba {
                None => reference_rgba = Some(rgba),
                Some(expected) => assert_eq!(
                    &rgba, expected,
                    "rotating inner ring start vertex (rot={rot}) must produce byte-identical output"
                ),
            }
        }
    }

    #[test]
    fn non_integer_tile_seam_never_double_blends_semi_transparent_tiles() {
        let vp = ViewportSize::new(256, 256).expect("valid viewport");
        let cam = MapCamera {
            center: LngLat::new(-0.17578125, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let png = encode_solid_png(256, 256, [255, 255, 255, 128]);
        let tile = decode_tile_bytes("http://127.0.0.1/semi.png", &png).expect("decode semi-transparent png");
        let placements = visible_tiles(cam.center, cam.zoom, vp).expect("visible tiles");
        let pairs: Vec<_> = placements.iter().copied().map(|p| (p, tile.clone())).collect();
        let reversed: Vec<_> = pairs.iter().rev().cloned().collect();

        let rgba = composite_map_rgba(vp, cam, &pairs, None, &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
            .expect("composite forward");
        let rgba_rev = composite_map_rgba(vp, cam, &reversed, None, &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
            .expect("composite reversed");

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let idx = (y * 256 + x) * 4;
            [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
        };

        let c127 = px_at(&rgba, 127, 128);
        let c128 = px_at(&rgba, 128, 128);
        let c129 = px_at(&rgba, 129, 128);
        assert_eq!(c127, c128, "seam column 128 must match left column 127");
        assert_eq!(c128, c129, "seam column 128 must match right column 129");
        assert_eq!(
            c128,
            [128, 128, 128, 255],
            "single 50% white over black must be [128,128,128,255]"
        );
        assert_eq!(rgba, rgba_rev, "reversing tile order must produce identical pixels");
    }

    #[test]
    fn rfc7946_rejects_unclosed_polygon_rings_and_features_missing_geometry() {
        let unclosed_outer = r#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1]]]}"#;
        let err =
            Map::validate_geojson(unclosed_outer.to_owned()).expect_err("unclosed outer ring must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let unclosed_hole = r#"{
        "type": "Polygon",
        "coordinates": [
            [[0,0],[10,0],[10,10],[0,10],[0,0]],
            [[2,2],[4,2],[4,4],[2,4]]
        ]
    }"#;
        let err = Map::validate_geojson(unclosed_hole.to_owned()).expect_err("unclosed inner ring must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let unclosed_multi = r#"{
        "type": "MultiPolygon",
        "coordinates": [
            [[[0,0],[5,0],[5,5],[0,5],[0,0]]],
            [[[10,10],[15,10],[15,15],[10,15]]]
        ]
    }"#;
        let err = Map::validate_geojson(unclosed_multi.to_owned())
            .expect_err("unclosed MultiPolygon ring must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let closed_outer = r#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}"#;
        assert_eq!(Map::validate_geojson(closed_outer.to_owned()).unwrap(), 1);

        let closed_hole = r#"{
        "type": "Polygon",
        "coordinates": [
            [[0,0],[10,0],[10,10],[0,10],[0,0]],
            [[2,2],[4,2],[4,4],[2,4],[2,2]]
        ]
    }"#;
        assert_eq!(Map::validate_geojson(closed_hole.to_owned()).unwrap(), 1);

        let closed_multi = r#"{
        "type": "MultiPolygon",
        "coordinates": [
            [[[0,0],[5,0],[5,5],[0,5],[0,0]]],
            [[[10,10],[15,10],[15,15],[10,15],[10,10]]]
        ]
    }"#;
        assert_eq!(Map::validate_geojson(closed_multi.to_owned()).unwrap(), 1);

        let missing_geom = r#"{"type":"Feature","properties":{}}"#;
        let err =
            Map::validate_geojson(missing_geom.to_owned()).expect_err("Feature missing geometry must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let fc_missing_geom = r#"{
        "type": "FeatureCollection",
        "features": [
            {"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":{}},
            {"type":"Feature","properties":{}}
        ]
    }"#;
        let err = Map::validate_geojson(fc_missing_geom.to_owned())
            .expect_err("FeatureCollection with Feature missing geometry must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let null_geom = r#"{"type":"Feature","geometry":null,"properties":{}}"#;
        assert_eq!(Map::validate_geojson(null_geom.to_owned()).unwrap(), 0);

        let point_feature =
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":{}}"#;
        assert_eq!(Map::validate_geojson(point_feature.to_owned()).unwrap(), 1);
    }

    #[test]
    fn http_relative_redirects_and_redirect_limit_are_handled_per_rfc9110() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let png_a = encode_solid_png(4, 4, [10, 20, 30, 255]);
        let png_b = encode_solid_png(4, 4, [40, 50, 60, 255]);
        let png_c = encode_solid_png(4, 4, [70, 80, 90, 255]);
        let png_d = encode_solid_png(4, 4, [100, 110, 120, 255]);

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            match path {
                                "/tiles/1/2/3.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: actual.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/1/2/actual.png" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png_a.len()
                                    );
                                    let _ = stream.write_all(hdr.as_bytes());
                                    let _ = stream.write_all(&png_a);
                                },
                                "/tiles/1/2/up.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: ../actual.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/1/actual.png" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png_b.len()
                                    );
                                    let _ = stream.write_all(hdr.as_bytes());
                                    let _ = stream.write_all(&png_b);
                                },
                                "/tiles/1/2/query.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: ?q=1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/1/2/query.png?q=1" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png_c.len()
                                    );
                                    let _ = stream.write_all(hdr.as_bytes());
                                    let _ = stream.write_all(&png_c);
                                },
                                "/tiles/1/2/root.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: /root/actual.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/root/actual.png" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png_d.len()
                                    );
                                    let _ = stream.write_all(hdr.as_bytes());
                                    let _ = stream.write_all(&png_d);
                                },
                                "/tiles/loop/0.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: 1.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/loop/1.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: 2.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/loop/2.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: 3.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                "/tiles/loop/3.png" => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 302 Found\r\nLocation: 4.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
                                _ => {
                                    let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                                },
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

        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let cases = [
            (format!("http://{addr}/tiles/1/2/3.png"), [10, 20, 30, 255]),
            (format!("http://{addr}/tiles/1/2/up.png"), [40, 50, 60, 255]),
            (format!("http://{addr}/tiles/1/2/query.png"), [70, 80, 90, 255]),
            (format!("http://{addr}/tiles/1/2/root.png"), [100, 110, 120, 255]),
        ];
        for (url, expected) in cases {
            let (tile, _) = fetch_tile_bytes_and_decode(&url, &sys, 3_000)
                .unwrap_or_else(|err| panic!("expected redirect {url} to succeed, got {err}"));
            assert_eq!(&tile.rgba[0..4], &expected, "decoded pixel mismatch for {url}");
        }

        let loop_url = format!("http://{addr}/tiles/loop/0.png");
        let err = fetch_tile_bytes_and_decode(&loop_url, &sys, 3_000)
            .expect_err("exceeding redirect hop cap must fail");
        assert!(
            matches!(err, MapError::TileFetch { .. }),
            "expected TileFetch on redirect limit, got {err:?}"
        );

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn file_tile_missing_in_authorized_dir_returns_enoent_and_unauthorized_returns_access_denied() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tiles_dir = dir.path().join("tiles");
        std::fs::create_dir_all(&tiles_dir).expect("create tiles dir");
        let existing_png = encode_solid_png(16, 16, [11, 22, 33, 255]);
        std::fs::write(tiles_dir.join("0_0_0.png"), &existing_png).expect("write existing png");

        let root_str = dir.path().to_string_lossy().to_string();
        let (granted_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": [root_str] }
        }))
        .expect("valid fs read capabilities");
        let granted_sys = System::new(
            Arc::new(Access {
                declared: granted_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );

        let ok_tpl = format!("file://{}/{{z}}_{{x}}_{{y}}.png", tiles_dir.display());
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };
        let pixels =
            Map::render_snapshot_rgba(cam, 64, 64, Some(ok_tpl), None, None, None, granted_sys.clone())
                .expect("existing authorized file tile must render");
        assert_eq!(&pixels[0..4], &[11, 22, 33, 255]);

        let missing_tpl = format!("file://{}/missing_{{z}}_{{x}}_{{y}}.png", tiles_dir.display());
        let missing_err =
            Map::render_snapshot_rgba(cam, 64, 64, Some(missing_tpl.clone()), None, None, None, granted_sys)
                .expect_err("missing file in authorized directory must fail");
        assert_eq!(
            missing_err.code(),
            Some("ENOENT"),
            "expected ENOENT for missing file inside authorized dir, got {missing_err:?}"
        );

        let (denied_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({})).expect("empty caps");
        let denied_sys = System::new(
            Arc::new(Access {
                declared: denied_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );
        let denied_err =
            Map::render_snapshot_rgba(cam, 64, 64, Some(missing_tpl), None, None, None, denied_sys)
                .expect_err("unauthorized file path must fail");
        assert_eq!(
            denied_err.code(),
            Some(nsh_core::element::codes::ACCESS_DENIED),
            "expected ERR_ACCESS_DENIED for unauthorized path, got {denied_err:?}"
        );
        let _ = JsError::from(MapError::NotFound("check".to_owned()));
    }

    #[test]
    fn css_named_colors_match_standard_srgb_hex_and_preserve_defaults() {
        let vp = ViewportSize::new(64, 64).expect("valid viewport");
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 2.0,
            bearing: None,
            pitch: None,
        };
        let pairs = [
            ("red", "#ff0000"),
            ("blue", "#0000ff"),
            ("green", "#008000"),
            ("yellow", "#ffff00"),
            ("orange", "#ffa500"),
            ("purple", "#800080"),
            ("gray", "#808080"),
            ("grey", "#808080"),
        ];
        for (named, hex) in pairs {
            let m_named = vec![MapMarker {
                id: "m".to_owned(),
                position: LngLat::new(0.0, 0.0),
                title: None,
                color: Some(named.to_owned()),
            }];
            let m_hex = vec![MapMarker {
                id: "m".to_owned(),
                position: LngLat::new(0.0, 0.0),
                title: None,
                color: Some(hex.to_owned()),
            }];
            let l_named = vec![MapPolyline {
                id: "l".to_owned(),
                points: vec![LngLat::new(-20.0, 0.0), LngLat::new(20.0, 0.0)],
                color: Some(named.to_owned()),
                width: Some(4.0),
            }];
            let l_hex = vec![MapPolyline {
                id: "l".to_owned(),
                points: vec![LngLat::new(-20.0, 0.0), LngLat::new(20.0, 0.0)],
                color: Some(hex.to_owned()),
                width: Some(4.0),
            }];
            let rgba_named =
                composite_map_rgba(vp, cam, &[], None, &l_named, &m_named, [0, 0, 0, 255], [0, 0, 0, 0])
                    .expect("composite named");
            let rgba_hex =
                composite_map_rgba(vp, cam, &[], None, &l_hex, &m_hex, [0, 0, 0, 255], [0, 0, 0, 0])
                    .expect("composite hex");
            assert_eq!(
                rgba_named, rgba_hex,
                "CSS named color `{named}` must render identically to `{hex}`"
            );
        }

        assert_eq!(DEFAULT_MARKER_RGBA, [239, 68, 68, 255]);
        assert_eq!(DEFAULT_POLYLINE_RGBA, [37, 99, 235, 255]);
    }

    static ASSET_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct AssetMapApp;

    impl Component for AssetMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tile_err_count = signal(0u32);
            let tpl = signal(None::<String>);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("asset_errs={}", tile_err_count.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = ASSET_TILE_TEMPLATE.lock().expect("lock asset template").clone();
                            tpl.set(next);
                        })
                        .child(text("LoadAssets")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(1.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                tile_err_count.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn headless_raster_map_view_loads_bundled_asset_tiles_and_reports_missing_assets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let color = [44u8, 188, 99, 255];
        let png = encode_solid_png(256, 256, color);
        for x in 0..2 {
            for y in 0..2 {
                let p = dir.path().join(format!("tiles/1/{x}/{y}.png"));
                std::fs::create_dir_all(p.parent().unwrap()).expect("create parent");
                std::fs::write(&p, &png).expect("write tile png");
            }
        }

        *ASSET_TILE_TEMPLATE.lock().expect("lock asset template") =
            Some("asset:/tiles/{z}/{x}/{y}.png".to_owned());
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<AssetMapApp>());
        cfg.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(dir.path().to_path_buf(), vec![])));

        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let latest_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start headless asset map app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *latest_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });
        app.wait_for("LoadAssets").expect("initial asset app render");
        app.press("LoadAssets").expect("press LoadAssets");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump headless");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 256
                && *h == 256
                && bytes[0..4] == color
            {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for bundled asset tile pixels");
        }
        app.wait_for("asset_errs=0")
            .expect("valid bundled asset tiles must not emit TileError");

        // Missing bundled asset tiles must emit TileError.
        *ASSET_TILE_TEMPLATE.lock().expect("lock asset template") =
            Some("asset:/tiles/missing/{z}/{x}/{y}.png".to_owned());
        let mut missing_cfg = EngineConfig::new(nsh_testing::windowed_root::<AssetMapApp>());
        missing_cfg.assets =
            Some(Arc::new(nsh_testing::DirectoryAssets::new(dir.path().to_path_buf(), vec![])));
        let mut missing_app =
            nsh_testing::Headless::start(missing_cfg).expect("start headless missing asset map app");
        missing_app
            .wait_for("LoadAssets")
            .expect("initial missing asset app render");
        missing_app
            .press("LoadAssets")
            .expect("press LoadAssets for missing");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            missing_app
                .wait(Duration::from_millis(30))
                .expect("pump headless");
            if !missing_app.shows("asset_errs=0") {
                break;
            }
            assert!(Instant::now() < deadline, "missing asset tile must emit TileError");
        }
    }

    static LARGE_VIEWPORT_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct LargeViewportMapApp;

    impl Component for LargeViewportMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let tpl = signal(None::<String>);

            view()
                .size_full()
                .flex_col()
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = LARGE_VIEWPORT_TEMPLATE
                                .lock()
                                .expect("lock large template")
                                .clone();
                            tpl.set(next);
                        })
                        .child(text("LoadTiles")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(120.0, 30.0),
                                    zoom: 4.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("PanAway")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(0.0, 0.0),
                                    zoom: 4.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("PanBack")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(4.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(2560))
                        .render_height(Some(1600))
                        .flex_shrink_0()
                        .w(px(2560.0))
                        .h(px(1600.0)),
                )
        }
    }

    fn tile_color_for_coord(z: u8, x: u32, y: u32) -> [u8; 4] {
        [
            ((x.wrapping_mul(17).wrapping_add(13)) % 200 + 20) as u8,
            ((y.wrapping_mul(29).wrapping_add(31)) % 200 + 20) as u8,
            ((u32::from(z).wrapping_mul(43).wrapping_add(x ^ y)) % 200 + 20) as u8,
            255,
        ]
    }

    #[test]
    fn large_2560x1600_viewport_keeps_all_80_visible_tiles_without_blank_holes() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let served_coords: Arc<Mutex<HashSet<(u8, u32, u32)>>> = Arc::new(Mutex::new(HashSet::new()));

        // Pre-encode tiny 4x4 PNGs per (4, x, y) for fast, deterministic HTTP responses.
        let mut preencoded: HashMap<(u8, u32, u32), Vec<u8>> = HashMap::new();
        for x in 0..16u32 {
            for y in 0..16u32 {
                preencoded.insert((4, x, y), encode_solid_png(4, 4, tile_color_for_coord(4, x, y)));
            }
        }
        let preencoded = Arc::new(preencoded);

        let stop_bg = Arc::clone(&stop);
        let served_bg = Arc::clone(&served_coords);
        let pngs_bg = Arc::clone(&preencoded);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
                            if parts.len() == 4
                                && parts[0] == "tiles"
                                && let (Ok(z), Ok(x), Ok(y)) = (
                                    parts[1].parse::<u8>(),
                                    parts[2].parse::<u32>(),
                                    parts[3].trim_end_matches(".png").parse::<u32>(),
                                )
                                && let Some(png) = pngs_bg.get(&(z, x, y))
                            {
                                served_bg.lock().expect("lock served").insert((z, x, y));
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    png.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(png);
                            } else {
                                let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            }
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        let vp = ViewportSize::new(2560, 1600).expect("valid viewport");
        let origin_placements = visible_tiles(LngLat::new(0.0, 0.0), 4.0, vp).expect("origin placements");
        assert_eq!(origin_placements.len(), 80, "2560x1600 at zoom 4 must span 80 visible tiles");

        *LARGE_VIEWPORT_TEMPLATE.lock().expect("lock large template") =
            Some(format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png"));

        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let latest_obs = Arc::clone(&latest_rgba);
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<LargeViewportMapApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(2600.0), Points(1800.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start large headless map app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *latest_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });
        app.wait_for("LoadTiles").expect("initial large app render");
        app.press("LoadTiles").expect("press LoadTiles");

        let check_all_tiles_painted = |placements: &[nsh_map::TilePlacement]| -> bool {
            let guard = latest_rgba.lock().expect("lock rgba");
            let Some((w, h, bytes)) = guard.as_ref() else {
                return false;
            };
            if *w != 2560 || *h != 1600 {
                return false;
            }
            for p in placements {
                let x0 = ((p.screen_x - 0.5).ceil() as i32).max(0);
                let y0 = ((p.screen_y - 0.5).ceil() as i32).max(0);
                let x1 = ((p.screen_x + p.size_px - 0.5).ceil() as i32).min(2560);
                let y1 = ((p.screen_y + p.size_px - 0.5).ceil() as i32).min(1600);
                let cx = ((x0 + x1) / 2) as usize;
                let cy = ((y0 + y1) / 2) as usize;
                let idx = (cy * 2560 + cx) * 4;
                let expected = tile_color_for_coord(p.coord.z, p.coord.x, p.coord.y);
                if bytes[idx..idx + 4] != expected {
                    return false;
                }
            }
            true
        };

        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            app.wait(Duration::from_millis(50)).expect("pump headless");
            if check_all_tiles_painted(&origin_placements) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for all 80 tiles at origin (served={}, latest={:?})",
                served_coords.lock().expect("lock served").len(),
                latest_rgba
                    .lock()
                    .expect("lock rgba")
                    .as_ref()
                    .map(|(w, h, _)| (*w, *h))
            );
        }

        // Pan away to a different region and verify its 80 tiles load without holes.
        let away_placements = visible_tiles(LngLat::new(120.0, 30.0), 4.0, vp).expect("away placements");
        app.press("PanAway").expect("press PanAway");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            app.wait(Duration::from_millis(50)).expect("pump headless");
            if check_all_tiles_painted(&away_placements) {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for panned-away tiles");
        }

        // Pan back to origin and verify all 80 tiles are complete again.
        app.press("PanBack").expect("press PanBack");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            app.wait(Duration::from_millis(50)).expect("pump headless");
            if check_all_tiles_painted(&origin_placements) {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for pan-back tiles");
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    struct NativeCameraSyncApp;

    impl Component for NativeCameraSyncApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let region_text = signal("region=init".to_owned());
            let unproj_text = signal("unproj=init".to_owned());

            view()
                .size_full()
                .flex_col()
                .child(text(move || region_text.get()))
                .child(text(move || unproj_text.get()))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                let center = api.screen_to_lng_lat(160.0, 120.0);
                                unproj_text.set(format!("unproj={:.1},{:.1}", center.lng, center.lat));
                            }
                        })
                        .child(text("CheckUnproj")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.set_zoom(7.0);
                            }
                        })
                        .child(text("SetZoom7")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .mode(MapRenderMode::Native)
                        .render_width(Some(320))
                        .render_height(Some(240))
                        .w(px(320.0))
                        .h(px(240.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if let MapViewEvent::RegionChange { camera } = ev {
                                region_text.set(format!(
                                    "region={:.1},{:.1},{:.1}",
                                    camera.center.lng, camera.center.lat, camera.zoom
                                ));
                            }
                        }),
                )
        }
    }

    #[test]
    fn native_region_change_updates_camera_signal_for_api_unprojection_and_set_zoom() {
        let mut app = nsh_testing::Headless::start(EngineConfig::new(nsh_testing::windowed_root::<
            NativeCameraSyncApp,
        >()))
        .expect("start headless native camera sync app");
        app.wait_for("region=init").expect("initial render");

        let native_id = app
            .screen()
            .layout_nodes()
            .into_iter()
            .find(|n| n.kind == nsh_core::ViewKind::Native)
            .expect("mounted native map view node")
            .id;
        app.native_event(
            &format!("view:{native_id}"),
            "regionChange",
            serde_json::json!({
                "center": { "lng": 15.0, "lat": 25.0 },
                "zoom": 5.0
            }),
        )
        .expect("dispatch native regionChange");
        app.wait_for("region=15.0,25.0,5.0")
            .expect("RegionChange event should report updated native camera");

        app.press("CheckUnproj").expect("press CheckUnproj");
        app.wait_for("unproj=15.0,25.0")
            .expect("screen_to_lng_lat at viewport center must reflect updated native camera");

        app.press("SetZoom7").expect("press SetZoom7");
        app.wait_for("region=15.0,25.0,7.0")
            .expect("set_zoom must preserve center updated by native gesture");
    }

    #[test]
    fn native_bridge_js_renders_geojson_antimeridian_retries_tiles_and_handles_pointers() {
        let html = build_native_map_html();
        let start = html.find("<script>").expect("script open") + "<script>".len();
        let end = html.rfind("</script>").expect("script close");
        let bridge_js = &html[start..end];

        let harness = r#"
const vm = require('vm');
const assert = require('assert');
const bridgeSource = process.env.BRIDGE_JS;

const emitted = [];
const drawOps = [];
const createdImages = [];
const canvasListeners = new Map();
const windowListeners = new Map();

function addListener(map, type, fn) {
  if (!map.has(type)) map.set(type, []);
  map.get(type).push(fn);
}
function dispatch(map, type, ev) {
  const list = map.get(type) || [];
  for (const fn of list) fn(ev);
}

let currentPath = [];
const ctx = {
  fillStyle: '',
  strokeStyle: '',
  lineWidth: 1,
  globalAlpha: 1,
  setTransform() {},
  save() {},
  restore() { this.globalAlpha = 1; },
  fillRect(x, y, w, h) { drawOps.push({ op: 'fillRect', fill: this.fillStyle, x, y, w, h }); },
  strokeRect(x, y, w, h) { drawOps.push({ op: 'strokeRect', x, y, w, h }); },
  drawImage(img, x, y, w, h) { drawOps.push({ op: 'drawImage', src: img.src, x, y, w, h }); },
  beginPath() { currentPath = []; },
  moveTo(x, y) { currentPath.push({ cmd: 'M', x, y }); },
  lineTo(x, y) { currentPath.push({ cmd: 'L', x, y }); },
  closePath() { currentPath.push({ cmd: 'Z' }); },
  arc(x, y, r) { currentPath.push({ cmd: 'A', x, y, r }); },
  fill(rule) { drawOps.push({ op: 'fill', rule: rule || 'nonzero', fill: this.fillStyle, alpha: this.globalAlpha, path: currentPath.slice() }); },
  stroke() { drawOps.push({ op: 'stroke', stroke: this.strokeStyle, width: this.lineWidth, path: currentPath.slice() }); }
};

const canvas = {
  clientWidth: 512,
  clientHeight: 256,
  width: 512,
  height: 256,
  getContext() { return ctx; },
  getBoundingClientRect() { return { left: 0, top: 0, width: 512, height: 256 }; },
  addEventListener(type, fn) { addListener(canvasListeners, type, fn); },
  setPointerCapture() {},
  releasePointerCapture() {}
};

class HostImage {
  constructor() {
    this._src = '';
    this.onload = null;
    this.onerror = null;
    createdImages.push(this);
  }
  set src(v) { this._src = v; }
  get src() { return this._src; }
}

const sandbox = {
  document: { getElementById(id) { return id === 'c' ? canvas : null; } },
  window: {
    devicePixelRatio: 1,
    addEventListener(type, fn) { addListener(windowListeners, type, fn); },
    ipc: { postMessage(raw) { emitted.push(JSON.parse(raw)); } }
  },
  Image: HostImage,
  Date,
  Math,
  Number,
  Array,
  Object,
  Map,
  JSON,
  String,
  Infinity
};
sandbox.globalThis = sandbox;
vm.runInNewContext(bridgeSource, sandbox);
const api = sandbox.window.__nshMap;
assert(api && typeof api.setProp === 'function' && typeof api.command === 'function');

// 1. GeoJSON rendering before explicit polylines/markers, plus update & clear.
drawOps.length = 0;
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
api.setProp('polylines', [{ id: 'p1', points: [{ lng: -10, lat: 0 }, { lng: 10, lat: 0 }], color: '#0000ff', width: 3 }]);
api.setProp('markers', [{ id: 'm1', position: { lng: 0, lat: 0 }, color: '#00ff00' }]);
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#ff0000', 'fill-opacity': 1, stroke: 'transparent' },
  geometry: {
    type: 'Polygon',
    coordinates: [
      [[-20, -20], [20, -20], [20, 20], [-20, 20], [-20, -20]],
      [[10, -10], [-10, -10], [-10, 10], [10, 10], [10, -10]]
    ]
  }
}));
const geoFillIdx = drawOps.findIndex(o => o.op === 'fill' && o.fill === '#ff0000' && o.rule === 'evenodd');
const polyStrokeIdx = drawOps.findIndex(o => o.op === 'stroke' && o.stroke === '#0000ff');
const markerFillIdx = drawOps.findIndex(o => o.op === 'fill' && o.fill === '#00ff00');
assert(geoFillIdx !== -1, 'GeoJSON polygon must be filled with evenodd');
assert(geoFillIdx < polyStrokeIdx, 'GeoJSON must render before explicit polylines');
assert(polyStrokeIdx < markerFillIdx, 'Polylines must render before markers');

drawOps.length = 0;
api.setProp('geojson', null);
assert.strictEqual(drawOps.findIndex(o => o.op === 'fill' && o.fill === '#ff0000'), -1, 'Clearing GeoJSON must remove layer');

// 2. Antimeridian polyline wraps across edges without crossing prime meridian center (x=256).
api.setProp('markers', []);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('polylines', [{ id: 'anti', points: [{ lng: 179, lat: 0 }, { lng: -179, lat: 0 }], color: '#ff0000', width: 6 }]);
const antiStrokes = drawOps.filter(o => o.op === 'stroke' && o.stroke === '#ff0000');
assert(antiStrokes.length >= 2, 'Expected periodic world copies on both edges');
for (const s of antiStrokes) {
  const xs = s.path.map(p => p.x);
  const segSpan = Math.abs(xs[1] - xs[0]);
  assert(segSpan < 10, `Antimeridian segment span must be ~2.84px, got ${segSpan}`);
  assert(!(Math.min(xs[0], xs[1]) < 256 && Math.max(xs[0], xs[1]) > 256), 'Must not cross center x=256');
}

// 3. Failed tile retry after camera change.
createdImages.length = 0;
emitted.length = 0;
api.setProp('polylines', []);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 0, bearing: null, pitch: null });
api.setProp('tileUrlTemplate', 'http://127.0.0.1/t/{z}/{x}/{y}.png');
assert.strictEqual(createdImages.length, 1);
const firstImg = createdImages[0];
firstImg.onerror();
assert(emitted.some(e => e.name === 'tileError' && e.data.url === 'http://127.0.0.1/t/0/0/0.png'));
api.setProp('camera', { center: { lng: 10, lat: 0 }, zoom: 0, bearing: null, pitch: null });
assert.strictEqual(createdImages.length, 2, 'Failed tile must be retried after camera update');
drawOps.length = 0;
createdImages[1].onload();
assert(drawOps.some(o => o.op === 'drawImage' && o.src === 'http://127.0.0.1/t/0/0/0.png'), 'Recovered tile must draw');
api.setProp('tileUrlTemplate', null);

// 4. Slow drag (30x 1px) commits pan and emits only one regionChange (plus optional internal previewCamera); in-place click emits only mapPress.
const publicEmitted = () => emitted.filter(e => e.name !== 'previewCamera');
emitted.length = 0;
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
dispatch(canvasListeners, 'pointerdown', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
for (let step = 1; step <= 30; step++) {
  dispatch(windowListeners, 'pointermove', { pointerId: 1, clientX: 256 + step, clientY: 128 });
}
dispatch(windowListeners, 'pointerup', { pointerId: 1, clientX: 286, clientY: 128 });
assert.strictEqual(publicEmitted().length, 1);
assert.strictEqual(publicEmitted()[0].name, 'regionChange');
assert(publicEmitted()[0].data.center.lng < -1, 'Slow drag must move camera west');

emitted.length = 0;
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
dispatch(canvasListeners, 'pointerdown', { pointerId: 2, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 2, clientX: 257, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 2, clientX: 257, clientY: 128 });
assert.strictEqual(publicEmitted().length, 1);
assert.strictEqual(publicEmitted()[0].name, 'mapPress');

// 5. pointercancel & lostpointercapture reset gesture; secondary pointer ignored.
emitted.length = 0;
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
dispatch(canvasListeners, 'pointerdown', { pointerId: 10, pointerType: 'touch', clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 99, clientX: 300, clientY: 128 }); // other pointer ignored
dispatch(windowListeners, 'pointermove', { pointerId: 10, clientX: 270, clientY: 128 });
dispatch(windowListeners, 'pointercancel', { pointerId: 10 });
dispatch(windowListeners, 'pointermove', { pointerId: 10, clientX: 400, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 10, clientX: 400, clientY: 128 });
assert.strictEqual(publicEmitted().length, 0, 'Cancelled gesture must not emit press or regionChange');

// 6. Overlapping markers select closest marker regardless of array order.
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
// At zoom 1, world=512px -> 10px east of center (256,128) is lng = (10/512)*360 = 7.03125
const mA = { id: 'A', position: { lng: 0, lat: 0 } };
const mB = { id: 'B', position: { lng: 7.03125, lat: 0 } };
for (const order of [[mA, mB], [mB, mA]]) {
  emitted.length = 0;
  api.setProp('markers', order);
  dispatch(canvasListeners, 'pointerdown', { pointerId: 30, pointerType: 'mouse', button: 0, clientX: 266, clientY: 128 });
  dispatch(windowListeners, 'pointerup', { pointerId: 30, clientX: 266, clientY: 128 });
  assert.strictEqual(emitted.length, 1);
  assert.strictEqual(emitted[0].name, 'markerPress');
  assert.strictEqual(emitted[0].data.id, 'B', 'Closest marker B must win regardless of array order');
}

// 7. Windows GPUI dual-channel: window.ipc.postMessage takes priority over window.chrome.webview.postMessage.
const chromeCalls = [];
sandbox.window.chrome = { webview: { postMessage(msg) { chromeCalls.push(msg); } } };
emitted.length = 0;
api.command('setZoom', 3);
assert.strictEqual(emitted.length, 1, 'window.ipc.postMessage must be preferred');
assert.strictEqual(chromeCalls.length, 0, 'window.chrome.webview must not be used when window.ipc exists');
delete sandbox.window.chrome;

// 8. pointercancel, lostpointercapture, and interactive=false restore committed camera; external camera terminates gesture.
api.setProp('markers', []);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
emitted.length = 0;
dispatch(canvasListeners, 'pointerdown', { pointerId: 40, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 40, clientX: 296, clientY: 128 });
dispatch(windowListeners, 'pointercancel', { pointerId: 40 });
dispatch(canvasListeners, 'pointerdown', { pointerId: 41, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 41, clientX: 256, clientY: 128 });
assert.strictEqual(publicEmitted().length, 1);
assert.strictEqual(publicEmitted()[0].name, 'mapPress');
assert(Math.abs(publicEmitted()[0].data.position.lng) < 1e-6, `pointercancel must restore center to 0, got ${publicEmitted()[0].data.position.lng}`);

emitted.length = 0;
dispatch(canvasListeners, 'pointerdown', { pointerId: 42, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 42, clientX: 296, clientY: 128 });
api.setProp('interactive', false);
api.setProp('interactive', true);
dispatch(canvasListeners, 'pointerdown', { pointerId: 43, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 43, clientX: 256, clientY: 128 });
assert(Math.abs(publicEmitted()[0].data.position.lng) < 1e-6, 'disabling interactive mid-drag must restore camera');

emitted.length = 0;
dispatch(canvasListeners, 'pointerdown', { pointerId: 44, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 44, clientX: 296, clientY: 128 });
api.setProp('camera', { center: { lng: 45, lat: 0 }, zoom: 2, bearing: null, pitch: null });
dispatch(windowListeners, 'pointercancel', { pointerId: 44 });
dispatch(canvasListeners, 'pointerdown', { pointerId: 45, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 45, clientX: 256, clientY: 128 });
assert(Math.abs(publicEmitted()[0].data.position.lng - 45) < 1e-4, 'external camera update must persist');

// 9. Exact 180-degree longitude delta rectangle [-90, 90] stays centered (not flipped to x=640).
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#ff0000', 'fill-opacity': 1, stroke: 'transparent' },
  geometry: {
    type: 'Polygon',
    coordinates: [[[-90, -10], [90, -10], [90, 10], [-90, 10], [-90, -10]]]
  }
}));
const rectFill = drawOps.find(o => o.op === 'fill' && o.fill === '#ff0000');
assert(rectFill, '180-degree rectangle must fill');
const rectXs = rectFill.path.filter(p => typeof p.x === 'number').map(p => p.x);
const rectSpan = Math.max(...rectXs) - Math.min(...rectXs);
assert(Math.abs(rectSpan - 256) < 1e-3, `180-deg rectangle span must be 256px, got ${rectSpan}`);

// 10. Default GeoJSON fill color + explicit fill-opacity: 1 must not multiply default alpha.
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { 'fill-opacity': 1, stroke: 'transparent' },
  geometry: {
    type: 'Polygon',
    coordinates: [[[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]]
  }
}));
const defFill = drawOps.find(o => o.op === 'fill' && o.rule === 'evenodd');
assert(defFill && defFill.fill === '#3b82f6' && defFill.alpha === 1, `Expected opaque #3b82f6 alpha=1, got ${JSON.stringify(defFill)}`);

// 11. 3D unclosed ring and non-object Feature.properties rejected in Native GeoJSON parser.
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Polygon',
  coordinates: [[[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 0, 2]]]
}));
assert.strictEqual(drawOps.filter(o => o.op === 'fill').length, 0, '3D unclosed ring must be rejected');
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: 42,
  geometry: { type: 'Point', coordinates: [0, 0] }
}));
assert.strictEqual(drawOps.filter(o => o.op === 'fill').length, 0, 'non-object Feature.properties must be rejected');
api.setProp('geojson', null);

// 12. replaceAll expands repeated placeholders {z}/{x}/{y}/{s}.
createdImages.length = 0;
api.setProp('hostManagedTiles', false);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
api.setProp('tileUrlTemplate', 'http://127.0.0.1/{s}/{z}/{x}/{y}.png?z={z}&x={x}&y={y}&s={s}');
assert(createdImages.length > 0);
for (const img of createdImages) {
  assert(!img.src.includes('{'), `All placeholders must be expanded, got ${img.src}`);
}

// 13. hostManagedTiles never fetches raw network URLs; only loads host-authorized tileData (even with whitespace-padded template).
api.setProp('tileUrlTemplate', null);
createdImages.length = 0;
api.setProp('hostManagedTiles', true);
api.setProp('tileData', {});
api.setProp('tileUrlTemplate', '  http://127.0.0.1/blocked/{z}/{x}/{y}.png \n');
assert.strictEqual(createdImages.length, 0, 'hostManagedTiles must never fetch raw tile URLs directly');
api.setProp('tileData', { 'http://127.0.0.1/blocked/1/0/0.png': 'data:image/png;base64,AAAA' });
assert.strictEqual(createdImages.length, 1);
assert.strictEqual(createdImages[0].src, 'data:image/png;base64,AAAA');

// 14. Bounded LRU tile cache evicts off-screen tiles beyond capacity 64 and releases Images.
api.setProp('hostManagedTiles', false);
api.setProp('tileUrlTemplate', null);
createdImages.length = 0;
api.setProp('camera', { center: { lng: -150, lat: 0 }, zoom: 6, bearing: null, pitch: null });
api.setProp('tileUrlTemplate', 'http://127.0.0.1/lru/{z}/{x}/{y}.png');
for (let step = 0; step < 30; step++) {
  api.setProp('camera', { center: { lng: -150 + step * 10, lat: 0 }, zoom: 6, bearing: null, pitch: null });
  for (const img of createdImages) {
    if (img.onload) img.onload();
  }
}
const releasedCount = createdImages.filter(img => img.src === '').length;
assert(releasedCount > 0, 'LRU eviction must release off-screen cached tile Images');
const beforeReturn = createdImages.length;
api.setProp('camera', { center: { lng: -150, lat: 0 }, zoom: 6, bearing: null, pitch: null });
assert(createdImages.length > beforeReturn, 'Evicted earliest tiles must be re-requested on return');

// 15. Wheel zoom mid-drag ends active drag cleanly so subsequent pointercancel cannot revert committed wheel zoom.
api.setProp('tileUrlTemplate', null);
api.setProp('markers', []);
api.setProp('polylines', []);
api.setProp('geojson', null);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
emitted.length = 0;
dispatch(canvasListeners, 'pointerdown', { pointerId: 60, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 60, clientX: 296, clientY: 128 });
dispatch(canvasListeners, 'wheel', { deltaY: -240, preventDefault() {} });
assert.strictEqual(publicEmitted().length, 1, 'wheel must emit one regionChange');
assert.strictEqual(publicEmitted()[0].name, 'regionChange');
const wheelCam = publicEmitted()[0].data;
assert(Math.abs(wheelCam.zoom - 3) < 1e-6, `wheel zoom must be 3, got ${wheelCam.zoom}`);
dispatch(windowListeners, 'pointercancel', { pointerId: 60 });
emitted.length = 0;
// Click 64px right of viewport center: at zoom 3 (world=2048px), +64px = +11.25 deg east of wheelCam.center.lng.
dispatch(canvasListeners, 'pointerdown', { pointerId: 61, pointerType: 'mouse', button: 0, clientX: 320, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 61, clientX: 320, clientY: 128 });
assert.strictEqual(emitted.length, 1);
assert.strictEqual(emitted[0].name, 'mapPress');
assert(Math.abs(emitted[0].data.position.lng - (wheelCam.center.lng + 11.25)) < 1e-4,
  `post-cancel click must match wheel camera (expected ${wheelCam.center.lng + 11.25}, got ${emitted[0].data.position.lng})`);

// 16. Functional CSS colors (4-arg rgb/rgba/hsl/hsla, rgb-slash, transparent, #rrggbbaa) override alpha uniformly when fill-opacity is explicit.
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
for (const [fillSpec, expectedBase] of [
  ['rgb(255, 0, 0, 0.25)', 'rgb(255, 0, 0)'],
  ['rgba(255,0,0,0.5)', 'rgb(255, 0, 0)'],
  ['hsl(0, 100%, 50%, 0.25)', 'hsl(0, 100%, 50%)'],
  ['hsla(0, 100%, 50%, 0.5)', 'hsl(0, 100%, 50%)'],
  ['rgb(255 0 0 / 50%)', 'rgb(255 0 0)'],
  ['#ff000080', '#ff0000'],
  ['transparent', 'rgb(0, 0, 0)']
]) {
  for (const opacity of [null, 0, 0.5, 1]) {
    const props = { fill: fillSpec, stroke: 'transparent' };
    if (opacity !== null) props['fill-opacity'] = opacity;
    drawOps.length = 0;
    api.setProp('geojson', JSON.stringify({
      type: 'Feature',
      properties: props,
      geometry: { type: 'Polygon', coordinates: [[[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]] }
    }));
    const fills = drawOps.filter(o => o.op === 'fill' && o.rule === 'evenodd');
    if (opacity === 0) {
      assert.strictEqual(fills.length, 0, `fill-opacity 0 must skip fill for ${fillSpec}`);
    } else if (opacity === null) {
      assert.strictEqual(fills.length, 1);
      assert.strictEqual(fills[0].fill, fillSpec, `omitted fill-opacity must preserve ${fillSpec}`);
      assert.strictEqual(fills[0].alpha, 1);
    } else {
      assert.strictEqual(fills.length, 1);
      assert.strictEqual(fills[0].fill, expectedBase, `explicit fill-opacity=${opacity} must strip alpha from ${fillSpec}, got ${fills[0].fill}`);
      assert.strictEqual(fills[0].alpha, opacity);
    }
  }
}

// 17. Wide low-zoom viewport (9216x256 at zoom 0) draws periodic vector copies beyond +/-16 world widths.
canvas.clientWidth = 9216;
canvas.width = 9216;
api.setProp('geojson', null);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 0, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('polylines', [{ id: 'wide', points: [{ lng: 0, lat: -30 }, { lng: 0, lat: 30 }], color: '#00ff00', width: 4 }]);
const wideXs = drawOps.filter(o => o.op === 'stroke' && o.stroke === '#00ff00').map(o => o.path[0].x);
assert(wideXs.some(x => Math.abs(x - 4608) < 1e-3), 'center copy at x=4608 must draw');
assert(wideXs.some(x => Math.abs(x - (4608 - 17 * 256)) < 1e-3), 'west copy at -17 worlds (x=256) must draw');
assert(wideXs.some(x => Math.abs(x - (4608 + 17 * 256)) < 1e-3), 'east copy at +17 worlds (x=8960) must draw');
canvas.clientWidth = 512;
canvas.width = 512;

// 18. Huge finite stroke-width (2^70) at zoom 0 is rejected cleanly without hanging and leaves bridge responsive.
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 0, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('polylines', [{ id: 'huge', points: [{ lng: -10, lat: 0 }, { lng: 10, lat: 0 }], color: '#ff0000', width: Math.pow(2, 70) }]);
assert.strictEqual(drawOps.filter(o => o.op === 'stroke' && o.stroke === '#ff0000').length, 0, 'huge polyline width must not draw or hang');
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { stroke: '#ff0000', 'stroke-width': Math.pow(2, 70) },
  geometry: { type: 'LineString', coordinates: [[-10, 0], [10, 0]] }
}));
assert.strictEqual(drawOps.filter(o => o.op === 'stroke' && o.stroke === '#ff0000').length, 0, 'huge GeoJSON stroke-width must be rejected');
emitted.length = 0;
api.command('setZoom', 5);
assert.strictEqual(emitted.length, 1);
assert.strictEqual(emitted[0].name, 'regionChange');
assert.strictEqual(emitted[0].data.zoom, 5, 'bridge must remain responsive after oversized stroke-width');

// 19. Periodic world copies for markers, GeoJSON Points, and marker hit-testing on 768x256 zoom 0.
canvas.clientWidth = 768;
canvas.width = 768;
canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 768, height: 256 });
api.setProp('polylines', []);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 0, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('markers', [{ id: 'world-pin', position: { lng: 0, lat: 0 }, color: '#00ff00' }]);
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#0000ff', 'fill-opacity': 1, stroke: 'transparent', 'point-radius': 5 },
  geometry: { type: 'Point', coordinates: [0, 0] }
}));
const markerArcs = drawOps.filter(o => o.op === 'fill' && o.fill === '#00ff00').map(o => o.path[0].x);
const pointArcs = drawOps.filter(o => o.op === 'fill' && o.fill === '#0000ff').map(o => o.path[0].x);
for (const expectedX of [128, 384, 640]) {
  assert(markerArcs.some(x => Math.abs(x - expectedX) < 1e-3), `marker must draw at x=${expectedX}, got ${markerArcs}`);
  assert(pointArcs.some(x => Math.abs(x - expectedX) < 1e-3), `GeoJSON Point must draw at x=${expectedX}, got ${pointArcs}`);
  emitted.length = 0;
  dispatch(canvasListeners, 'pointerdown', { pointerId: 70 + expectedX, pointerType: 'mouse', button: 0, clientX: expectedX, clientY: 128 });
  dispatch(windowListeners, 'pointerup', { pointerId: 70 + expectedX, clientX: expectedX, clientY: 128 });
  assert.strictEqual(emitted.length, 1);
  assert.strictEqual(emitted[0].name, 'markerPress', `click at periodic copy x=${expectedX} must hit marker`);
  assert.strictEqual(emitted[0].data.id, 'world-pin');
}
canvas.clientWidth = 512;
canvas.width = 512;
canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 512, height: 256 });

// 20. Full 360-degree longitude polygon [-180..180] preserves full world span (not collapsed to 0px), and 1e-50 stroke-width rejected.
api.setProp('markers', []);
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#ff0000', 'fill-opacity': 1, stroke: 'transparent' },
  geometry: {
    type: 'Polygon',
    coordinates: [[[-180, -20], [180, -20], [180, 20], [-180, 20], [-180, -20]]]
  }
}));
const fullBandFill = drawOps.find(o => o.op === 'fill' && o.fill === '#ff0000');
assert(fullBandFill, 'full [-180, 180] longitude band polygon must fill');
const bandXs = fullBandFill.path.filter(p => typeof p.x === 'number').map(p => p.x);
const bandSpan = Math.max(...bandXs) - Math.min(...bandXs);
assert(Math.abs(bandSpan - 512) < 1e-3, `full 360-deg polygon span at zoom 1 must be 512px, got ${bandSpan}`);

drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#ff0000', 'fill-opacity': 1, 'stroke-width': 1e-50 },
  geometry: { type: 'Polygon', coordinates: [[[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]] }
}));
assert.strictEqual(drawOps.filter(o => o.op === 'fill' && o.fill === '#ff0000').length, 0, 'f32-underflow stroke-width 1e-50 must be rejected');
api.setProp('geojson', null);

// 21. Host echo of local regionChange (_nshAckSeq) does NOT cancel a newly started drag, whereas external update DOES.
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 2, bearing: null, pitch: null });
emitted.length = 0;
dispatch(canvasListeners, 'wheel', { deltaY: -240, preventDefault() {} });
assert.strictEqual(emitted.length, 1);
const wheelEvent = emitted[0].data;
assert(typeof wheelEvent._nshSeq === 'number', 'regionChange must include _nshSeq');
assert(Math.abs(wheelEvent.zoom - 3) < 1e-6);

// User begins a new drag BEFORE host echoes the wheel camera back.
dispatch(canvasListeners, 'pointerdown', { pointerId: 80, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 80, clientX: 296, clientY: 128 });
// Host echo arrives mid-drag with matching _nshAckSeq -> must NOT abort drag!
api.setProp('camera', {
  center: wheelEvent.center,
  zoom: wheelEvent.zoom,
  bearing: null,
  pitch: null,
  _nshAckSeq: wheelEvent._nshSeq
});
// User continues dragging another +40px (total +80px -> center shifts west by 80/2048 * 360 = -14.0625 deg) and releases.
dispatch(windowListeners, 'pointermove', { pointerId: 80, clientX: 336, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 80, clientX: 336, clientY: 128 });
assert.strictEqual(publicEmitted().length, 2, 'drag after wheel + echo must still complete and emit second regionChange');
assert(Math.abs(publicEmitted()[1].data.zoom - 3) < 1e-6);
assert(Math.abs(publicEmitted()[1].data.center.lng - (-14.0625)) < 1e-3,
  `second drag must preserve full 80px displacement (-14.0625), got ${publicEmitted()[1].data.center.lng}`);

// Genuine external camera update (no _nshAckSeq) mid-drag MUST still terminate the drag.
emitted.length = 0;
dispatch(canvasListeners, 'pointerdown', { pointerId: 81, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 81, clientX: 296, clientY: 128 });
api.setProp('camera', { center: { lng: 45, lat: 0 }, zoom: 5, bearing: null, pitch: null, _nshExtSeq: 1 });
dispatch(windowListeners, 'pointermove', { pointerId: 81, clientX: 336, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 81, clientX: 336, clientY: 128 });
assert.strictEqual(publicEmitted().length, 0, 'genuine external camera update must terminate active drag');

// 22. _nshExtSeq propagates from external camera update into subsequent regionChange events, and ACK on same extSeq keeps new drag alive.
emitted.length = 0;
api.setProp('camera', { center: { lng: 10, lat: 0 }, zoom: 4, bearing: null, pitch: null, _nshExtSeq: 9 });
dispatch(canvasListeners, 'wheel', { deltaY: -240, preventDefault() {} });
assert.strictEqual(publicEmitted().length, 1);
assert.strictEqual(publicEmitted()[0].data._nshExtSeq, 9, 'regionChange must echo applied _nshExtSeq');
const seq9 = publicEmitted()[0].data._nshSeq;
// Start new drag on extSeq 9, receive ACK for seq9 with same extSeq 9 -> drag continues!
dispatch(canvasListeners, 'pointerdown', { pointerId: 90, pointerType: 'mouse', button: 0, clientX: 256, clientY: 128 });
dispatch(windowListeners, 'pointermove', { pointerId: 90, clientX: 296, clientY: 128 });
api.setProp('camera', { center: publicEmitted()[0].data.center, zoom: publicEmitted()[0].data.zoom, bearing: null, pitch: null, _nshAckSeq: seq9, _nshExtSeq: 9 });
dispatch(windowListeners, 'pointermove', { pointerId: 90, clientX: 336, clientY: 128 });
dispatch(windowListeners, 'pointerup', { pointerId: 90, clientX: 336, clientY: 128 });
assert.strictEqual(publicEmitted().length, 2, 'ACK with matching _nshExtSeq must preserve active drag');
assert.strictEqual(publicEmitted()[1].data._nshExtSeq, 9);

// 23. GeoJSON fill: null falls back to marker-color, while valid string fill takes precedence.
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1, bearing: null, pitch: null });
drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: null, 'marker-color': '#ff0000', stroke: 'transparent' },
  geometry: { type: 'Point', coordinates: [0, 0] }
}));
const nullFillOp = drawOps.find(o => o.op === 'fill' && o.fill === '#ff0000');
assert(nullFillOp && nullFillOp.alpha === 1, `fill: null must fall back to opaque #ff0000, got ${JSON.stringify(nullFillOp)}`);

drawOps.length = 0;
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#00ff00', 'marker-color': '#ff0000', stroke: 'transparent' },
  geometry: { type: 'Point', coordinates: [0, 0] }
}));
const greenFillOp = drawOps.find(o => o.op === 'fill' && o.fill === '#00ff00');
assert(greenFillOp && greenFillOp.alpha === 1, `explicit string fill must take precedence over marker-color`);
"#;

        let output = Command::new("node")
            .arg("-e")
            .arg(harness)
            .env("BRIDGE_JS", bridge_js)
            .output()
            .expect("execute node to verify native bridge JS");
        assert!(
            output.status.success(),
            "Native bridge JS verification failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn viewport_size_and_decoded_tile_bounds_prevent_overflow_and_panics() {
        let cam = MapCamera::default();
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());

        let huge_err =
            Map::render_snapshot_rgba(cam, 2_147_483_648, 1_073_741_824, None, None, None, None, sys.clone())
                .expect_err("2^31 x 2^30 viewport must return EINVAL");
        assert_eq!(huge_err.code(), Some("EINVAL"));

        let overflow_err =
            Map::render_snapshot_rgba(cam, u32::MAX, u32::MAX, None, None, None, None, sys.clone())
                .expect_err("u32::MAX x u32::MAX viewport must return EINVAL");
        assert_eq!(overflow_err.code(), Some("EINVAL"));

        let direct_huge = ViewportSize {
            width: 100_000,
            height: 100_000,
        };
        let direct_err = composite_map_rgba(
            direct_huge,
            cam,
            &[],
            None,
            &[],
            &[],
            DEFAULT_BACKGROUND_RGBA,
            DEFAULT_GRID_RGBA,
        )
        .expect_err("oversized direct ViewportSize must return InvalidInput");
        assert!(matches!(direct_err, MapError::InvalidInput(_)));

        const {
            assert!(2560 * 1600 <= MAX_VIEWPORT_PIXELS);
        }
        let ok_2560 = Map::render_snapshot_rgba(cam, 2560, 1600, None, None, None, None, sys)
            .expect("2560x1600 viewport must succeed");
        assert_eq!(ok_2560.len(), 2560 * 1600 * 4);

        let vp = ViewportSize::new(64, 64).expect("valid viewport");
        let placement = visible_tiles(cam.center, cam.zoom, vp).expect("visible tiles")[0];
        let bad_short = DecodedTile {
            width: 1,
            height: 1,
            rgba: Arc::from([1u8, 2, 3]),
        };
        assert!(matches!(
            composite_map_rgba(
                vp,
                cam,
                &[(placement, bad_short)],
                None,
                &[],
                &[],
                [0, 0, 0, 255],
                [0, 0, 0, 0]
            ),
            Err(MapError::InvalidInput(_))
        ));

        let bad_overflow = DecodedTile {
            width: u32::MAX,
            height: u32::MAX,
            rgba: Arc::from([]),
        };
        assert!(matches!(
            composite_map_rgba(
                vp,
                cam,
                &[(placement, bad_overflow)],
                None,
                &[],
                &[],
                [0, 0, 0, 255],
                [0, 0, 0, 0]
            ),
            Err(MapError::InvalidInput(_))
        ));

        let good_tile = DecodedTile {
            width: 1,
            height: 1,
            rgba: Arc::from([12u8, 34, 56, 255]),
        };
        let pixels = composite_map_rgba(
            vp,
            cam,
            &[(placement, good_tile)],
            None,
            &[],
            &[],
            [0, 0, 0, 255],
            [0, 0, 0, 0],
        )
        .expect("valid 1x1 DecodedTile must composite");
        assert!(pixels.as_chunks::<4>().0.contains(&[12, 34, 56, 255]));
    }

    #[test]
    fn decode_tile_bytes_rejects_oversized_png_before_pixel_allocation_and_accepts_1024() {
        let huge_png = encode_solid_png(8192, 8192, [10, 20, 30, 255]);
        assert!(
            huge_png.len() < 8 * 1024 * 1024,
            "encoded 8192x8192 solid PNG should stay under 8 MiB payload limit"
        );
        let err = decode_tile_bytes("http://127.0.0.1/huge.png", &huge_png)
            .expect_err("8192x8192 PNG must be rejected by image::Limits");
        assert!(matches!(err, MapError::TileFetch { .. }));

        let boundary_png = encode_solid_png(1024, 1024, [99, 88, 77, 255]);
        let decoded = decode_tile_bytes("http://127.0.0.1/max.png", &boundary_png)
            .expect("1024x1024 boundary PNG must succeed");
        assert_eq!((decoded.width, decoded.height), (1024, 1024));
        assert_eq!(&decoded.rgba[0..4], &[99, 88, 77, 255]);
    }

    #[test]
    fn exact_180_degree_rectangle_fills_center_invariantly_under_reversal_and_rotation() {
        let vp = ViewportSize::new(512, 256).expect("valid viewport");
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let base = [[-90.0, -10.0], [90.0, -10.0], [90.0, 10.0], [-90.0, 10.0]];
        let mut reversed = base;
        reversed.reverse();

        let mut reference: Option<Vec<u8>> = None;
        for ring_src in [base, reversed] {
            for rot in 0..ring_src.len() {
                let mut ring = Vec::with_capacity(ring_src.len() + 1);
                for i in 0..ring_src.len() {
                    ring.push(ring_src[(rot + i) % ring_src.len()]);
                }
                ring.push(ring[0]);

                let raw = serde_json::json!({
                    "type": "Feature",
                    "properties": { "fill": "#ff0000", "fill-opacity": 1.0, "stroke": "transparent" },
                    "geometry": { "type": "Polygon", "coordinates": [ring] }
                })
                .to_string();
                let doc = GeoJsonDocument::parse(&raw).expect("valid 180-deg rectangle");
                let rgba =
                    composite_map_rgba(vp, cam, &[], Some(&doc), &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
                        .expect("composite");

                let px_at = |x: usize, y: usize| -> [u8; 4] {
                    let idx = (y * 512 + x) * 4;
                    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
                };
                assert_eq!(px_at(256, 128), [255, 0, 0, 255], "center of [-90,90] rectangle must be filled");
                assert_eq!(
                    px_at(10, 128),
                    [0, 0, 0, 255],
                    "far west outside [-90,90] must remain background"
                );
                assert_eq!(
                    px_at(502, 128),
                    [0, 0, 0, 255],
                    "far east outside [-90,90] must remain background"
                );

                match &reference {
                    None => reference = Some(rgba),
                    Some(expected) => assert_eq!(&rgba, expected, "all windings/rotations must match"),
                }
            }
        }
    }

    #[test]
    fn percent_encoded_file_urls_and_directory_assets_with_query_or_fragment_resolve_correctly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sub = dir.path().join("map tiles");
        std::fs::create_dir_all(&sub).expect("create dir with space");
        let special_file = sub.join("北京 #1%25.png");
        let color = [201u8, 102, 53, 255];
        let png = encode_solid_png(8, 8, color);
        std::fs::write(&special_file, &png).expect("write special file");

        let file_url = url::Url::from_file_path(&special_file)
            .expect("encode file URL")
            .to_string();
        assert!(file_url.contains("%20") && file_url.contains("%23") && file_url.contains("%25"));

        let root_str = dir.path().to_string_lossy().to_string();
        let (granted_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": [root_str] }
        }))
        .expect("valid caps");
        let granted_sys = System::new(
            Arc::new(Access {
                declared: granted_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );

        let (tile, _) = fetch_tile_bytes_and_decode(&file_url, &granted_sys, 2_000)
            .expect("percent-encoded authorized file URL must decode");
        assert_eq!(&tile.rgba[0..4], &color);

        let missing_url = url::Url::from_file_path(sub.join("缺失 #2.png"))
            .expect("encode missing file URL")
            .to_string();
        let missing_err = fetch_tile_bytes_and_decode(&missing_url, &granted_sys, 2_000)
            .expect_err("missing percent-encoded file must fail");
        assert_eq!(JsError::from(missing_err).code(), Some("ENOENT"));

        let (empty_caps, _) = Capabilities::from_json_lenient(&serde_json::json!({})).expect("empty caps");
        let denied_sys = System::new(
            Arc::new(Access {
                declared: empty_caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );
        let denied_err = fetch_tile_bytes_and_decode(&file_url, &denied_sys, 2_000)
            .expect_err("unauthorized percent-encoded file must fail");
        assert_eq!(JsError::from(denied_err).code(), Some(nsh_core::element::codes::ACCESS_DENIED));

        let asset_tile = dir.path().join("tiles/0/0/0.png");
        std::fs::create_dir_all(asset_tile.parent().unwrap()).expect("create asset tile parent");
        std::fs::write(&asset_tile, &png).expect("write asset tile");

        let empty_dir = dir.path().join("empty_assets");
        std::fs::create_dir_all(&empty_dir).expect("create empty assets dir");

        for base in [
            nsh_core::image::AssetBase::Directory(dir.path().to_path_buf()),
            nsh_core::image::AssetBase::Directories(vec![empty_dir.clone(), dir.path().to_path_buf()]),
        ] {
            let asset_sys =
                System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                    .with_asset_base(Some(base));
            for uri in [
                "asset:/tiles/0/0/0.png",
                "asset:/tiles/0/0/0.png?v=2",
                "asset:/tiles/0/0/0.png#frag",
                "asset:/tiles/0/0/0.png?v=2#frag",
            ] {
                let (decoded, _) = fetch_tile_bytes_and_decode(uri, &asset_sys, 2_000)
                    .unwrap_or_else(|err| panic!("asset URI {uri} must succeed: {err}"));
                assert_eq!(&decoded.rgba[0..4], &color, "pixel mismatch for {uri}");
            }
        }
    }

    #[test]
    fn rfc7946_3d_ring_closure_and_feature_properties_type_validation() {
        for invalid in [
            r#"{"type":"Polygon","coordinates":[[[0,0,1],[1,0,1],[1,1,1],[0,0,2]]]}"#,
            r#"{"type":"Polygon","coordinates":[[[0,0,1],[1,0,1],[1,1,1],[0,0]]]}"#,
            r#"{"type":"Polygon","coordinates":[[[0,0,"bad"],[1,0,1],[1,1,1],[0,0,"bad"]]]}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":42}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":"text"}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":[1,2]}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":true}"#,
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":42}]}"#,
        ] {
            let err = Map::validate_geojson(invalid.to_owned())
                .expect_err(&format!("invalid GeoJSON must be rejected: {invalid}"));
            assert_eq!(err.code(), Some("EINVAL"), "expected EINVAL for {invalid}");
        }

        for valid in [
            r#"{"type":"Polygon","coordinates":[[[0,0,1],[1,0,1],[1,1,1],[0.0,0.0,1.0]]]}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0,5]},"properties":null}"#,
            r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]},"properties":{}}"#,
        ] {
            assert_eq!(
                Map::validate_geojson(valid.to_owned())
                    .unwrap_or_else(|e| panic!("valid GeoJSON must pass: {valid}: {e:?}")),
                1
            );
        }
    }

    static PLUGIN_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct PluginTileMapApp;

    impl Component for PluginTileMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let errs = signal(0u32);
            let tpl = signal(None::<String>);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("plugin_errs={}", errs.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = PLUGIN_TILE_TEMPLATE.lock().expect("lock plugin template").clone();
                            tpl.set(next);
                        })
                        .child(text("LoadPluginTile")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn component_trusted_paths_plugin_dir_allows_authorized_file_tiles_in_headless_map_view() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tiles_dir = dir.path().join("tiles");
        std::fs::create_dir_all(&tiles_dir).expect("create tiles dir");
        let color = [123u8, 45, 210, 255];
        let png = encode_solid_png(16, 16, color);
        std::fs::write(tiles_dir.join("0_0_0.png"), &png).expect("write plugin tile");

        let mut paths = TrustedPaths::default();
        paths.plugin_dir = Some(dir.path().to_path_buf());
        let (caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": ["${pluginDir}/tiles"] }
        }))
        .expect("valid pluginDir fs.read capabilities");
        *PLUGIN_TILE_TEMPLATE.lock().expect("lock plugin template") =
            Some("file://${pluginDir}/tiles/{z}_{x}_{y}.png".to_owned());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<PluginTileMapApp>().capabilities(caps));
        cfg.context = EngineContext::default().with(paths);
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let latest_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start plugin_dir headless app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *latest_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });
        app.wait_for("LoadPluginTile").expect("initial render");
        app.press("LoadPluginTile").expect("press LoadPluginTile");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump plugin_dir app");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 256
                && *h == 256
                && bytes[0..4] == color
            {
                break;
            }
            assert!(Instant::now() < deadline, "plugin_dir file tile must render");
        }
        app.wait_for("plugin_errs=0")
            .expect("authorized ${pluginDir} file tile must emit zero TileError");
    }

    #[test]
    fn pending_bridge_queue_preserves_prop_command_ordering_and_coalesces_between_barriers() {
        let mut q = PendingBridgeQueue::default();
        q.push_prop(
            "camera",
            Some(serde_json::json!({ "center": { "lng": 0.0, "lat": 0.0 }, "zoom": 1.0 })),
        );
        q.push_prop(
            "camera",
            Some(serde_json::json!({ "center": { "lng": 0.0, "lat": 0.0 }, "zoom": 2.0 })),
        );
        q.push_command("setZoom", serde_json::json!(7.0));
        q.push_prop(
            "camera",
            Some(serde_json::json!({ "center": { "lng": 0.0, "lat": 0.0 }, "zoom": 4.0 })),
        );
        q.push_prop(
            "camera",
            Some(serde_json::json!({ "center": { "lng": 0.0, "lat": 0.0 }, "zoom": 5.0 })),
        );

        let scripts = q.drain_scripts();
        assert_eq!(
            scripts.len(),
            3,
            "adjacent props before/after command must coalesce without crossing command"
        );
        assert!(scripts[0].contains("setProp(\"camera\"") && scripts[0].contains("2.0"));
        assert!(scripts[1].contains("command(\"setZoom\", 7.0)"));
        assert!(scripts[2].contains("setProp(\"camera\"") && scripts[2].contains("5.0"));
        assert!(q.is_empty());
    }

    static POLICY_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);
    static POLICY_MODE: Mutex<MapRenderMode> = Mutex::new(MapRenderMode::Raster);

    struct PolicyMapApp;

    impl Component for PolicyMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let errs = signal(0u32);
            let tpl = POLICY_TEMPLATE.lock().expect("lock policy template").clone();
            let mode = *POLICY_MODE.lock().expect("lock policy mode");

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("policy_errs={}", errs.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(tpl)
                        .mode(mode)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn raster_and_native_modes_enforce_host_network_policy_and_refuse_connections() {
        let server = LocalTileServer::start([88, 177, 66, 255]);
        *POLICY_TEMPLATE.lock().expect("lock policy template") = Some(server.url_template());

        *POLICY_MODE.lock().expect("lock policy mode") = MapRenderMode::Raster;
        let refuse: RefuseConnections = Arc::new(|target| JsError::Error(format!("blocked: {target}")));
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<PolicyMapApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.context = EngineContext::default().with(refuse.clone());
        let mut app = nsh_testing::Headless::start(cfg).expect("start refused raster app");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump refused raster");
            if !app.shows("policy_errs=0") {
                break;
            }
            assert!(Instant::now() < deadline, "refused Raster map must emit TileError");
        }
        assert_eq!(
            server.hits.load(Ordering::Relaxed),
            0,
            "refused Raster map must make zero HTTP requests"
        );

        *POLICY_MODE.lock().expect("lock policy mode") = MapRenderMode::Native;
        let mut native_refused = EngineConfig::new(nsh_testing::windowed_root::<PolicyMapApp>());
        native_refused.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        native_refused.context = EngineContext::default().with(refuse);
        let mut app_nr = nsh_testing::Headless::start(native_refused).expect("start refused native app");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app_nr
                .wait(Duration::from_millis(30))
                .expect("pump refused native");
            if !app_nr.shows("policy_errs=0") {
                break;
            }
            assert!(Instant::now() < deadline, "refused Native map must emit TileError");
        }
        assert_eq!(
            server.hits.load(Ordering::Relaxed),
            0,
            "refused Native map must make zero HTTP requests"
        );

        let mut native_allowed = EngineConfig::new(nsh_testing::windowed_root::<PolicyMapApp>());
        native_allowed.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        let mut app_na = nsh_testing::Headless::start(native_allowed).expect("start allowed native app");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app_na
                .wait(Duration::from_millis(30))
                .expect("pump allowed native");
            if server.hits.load(Ordering::Relaxed) >= 1 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "allowed Native map must fetch authorized tile via host"
            );
        }
        app_na
            .wait_for("policy_errs=0")
            .expect("allowed Native map must have zero tile errors");
    }

    static BOUNDED_CONCURRENCY_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct BoundedConcurrencyMapApp;

    impl Component for BoundedConcurrencyMapApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let tpl = signal(None::<String>);

            view()
                .size_full()
                .flex_col()
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = BOUNDED_CONCURRENCY_TEMPLATE
                                .lock()
                                .expect("lock bounded template")
                                .clone();
                            tpl.set(next);
                        })
                        .child(text("StartBounded")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(120.0, 30.0),
                                    zoom: 4.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("PanBounded")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(4.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(2560))
                        .render_height(Some(1600))
                        .flex_shrink_0()
                        .w(px(2560.0))
                        .h(px(1600.0)),
                )
        }
    }

    #[test]
    fn bounded_concurrency_limits_inflight_fetches_and_cancels_offscreen_tiles_on_pan() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let png = Arc::new(encode_solid_png(4, 4, [55, 110, 165, 255]));

        let stop_bg = Arc::clone(&stop);
        let active_bg = Arc::clone(&active);
        let peak_bg = Arc::clone(&peak);
        let png_bg = Arc::clone(&png);
        let handle = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let active = Arc::clone(&active_bg);
                        let peak = Arc::clone(&peak_bg);
                        let png = Arc::clone(&png_bg);
                        workers.push(std::thread::spawn(move || {
                        let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(cur, Ordering::SeqCst);
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            std::thread::sleep(Duration::from_millis(15));
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                png.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&png);
                        }
                        active.fetch_sub(1, Ordering::SeqCst);
                    }));
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        *BOUNDED_CONCURRENCY_TEMPLATE
            .lock()
            .expect("lock bounded template") = Some(format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png"));
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<BoundedConcurrencyMapApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(2600.0), Points(1800.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start bounded concurrency app");
        app.wait_for("StartBounded").expect("initial render");
        app.press("StartBounded").expect("press StartBounded");
        app.wait(Duration::from_millis(60)).expect("let first batch run");
        app.press("PanBounded").expect("pan away mid-load");
        app.wait(Duration::from_millis(350)).expect("settle after pan");

        let max_concurrent = peak.load(Ordering::SeqCst);
        assert!(
            (1..=8).contains(&max_concurrent),
            "peak concurrent tile fetches must be bounded by semaphore (<= 8), got {max_concurrent}"
        );

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    struct MeasuredLayoutApp;

    impl Component for MeasuredLayoutApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let rw = signal(Some(320u32));
            let rh = signal(Some(240u32));
            let proj_text = signal("proj=init".to_owned());
            let marker_text = signal("marker=none".to_owned());

            view()
                .size_full()
                .flex_col()
                .child(text(move || proj_text.get()))
                .child(text(move || marker_text.get()))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            rw.set(Some(640));
                            rh.set(Some(480));
                        })
                        .child(text("ChangePreset")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                let pt = api.lng_lat_to_screen(LngLat::new(0.0, 0.0));
                                let geo = api.screen_to_lng_lat(160.0, 120.0);
                                proj_text.set(format!(
                                    "proj={:.0},{:.0}|{:.1},{:.1}",
                                    pt.x, pt.y, geo.lng, geo.lat
                                ));
                            }
                        })
                        .child(text("CheckProj")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .markers(vec![MapMarker {
                            id: "center-pin".to_owned(),
                            position: LngLat::new(0.0, 0.0),
                            title: Some("Center".to_owned()),
                            color: None,
                        }])
                        .render_width(rw)
                        .render_height(rh)
                        .flex_shrink_0()
                        .w(px(320.0))
                        .h(px(240.0))
                        .on_marker_press(move |ev: &MapViewEvent| {
                            if let MapViewEvent::MarkerPress { id, .. } = ev {
                                marker_text.set(format!("marker={id}"));
                            }
                        }),
                )
        }
    }

    #[test]
    fn changing_preset_render_size_after_layout_does_not_clobber_measured_viewport() {
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<MeasuredLayoutApp>());
        cfg.viewport = nsh_core::geometry::Size::new(Points(800.0), Points(600.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start measured layout app");
        app.wait_for("proj=init").expect("initial render");

        app.press("ChangePreset")
            .expect("change preset render_width/render_height");
        app.press("CheckProj")
            .expect("check projection after preset change");
        app.wait_for("proj=160,120|0.0,0.0")
            .expect("measured 320x240 layout viewport must not be overwritten by preset 640x480");

        app.press_at("label:Interactive Map", Point::new(Points(160.0), Points(120.0)))
            .expect("press center of 320x240 MapView");
        app.wait_for("marker=center-pin")
            .expect("marker hit-testing at measured center (160,120) must succeed");
    }

    #[test]
    fn bounded_file_and_asset_reads_reject_oversized_payloads_before_full_read() {
        let dir = tempfile::tempdir().expect("tempdir");
        let big_path = dir.path().join("tiles/0_0_0.png");
        std::fs::create_dir_all(big_path.parent().unwrap()).expect("create parent");
        std::fs::write(&big_path, vec![0u8; 9 * 1024 * 1024]).expect("write 9 MiB file");

        let ok_path = dir.path().join("tiles/ok.png");
        let ok_color = [33u8, 144, 211, 255];
        std::fs::write(&ok_path, encode_solid_png(8, 8, ok_color)).expect("write ok png");

        let root_str = dir.path().to_string_lossy().to_string();
        let (caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": [root_str] }
        }))
        .expect("valid caps");
        let sys = System::new(
            Arc::new(Access {
                declared: caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        )
        .with_asset_base(Some(nsh_core::image::AssetBase::Directory(dir.path().to_path_buf())));

        let big_file_url = url::Url::from_file_path(&big_path).unwrap().to_string();
        let err = fetch_tile_bytes_and_decode(&big_file_url, &sys, 2_000)
            .expect_err("9 MiB file tile must be rejected");
        assert!(
            matches!(&err, MapError::TileFetch { message, .. } if message.contains("byte limit")),
            "expected byte-limit TileFetch for oversized file, got {err:?}"
        );

        let err_asset = fetch_tile_bytes_and_decode("asset:/tiles/0_0_0.png", &sys, 2_000)
            .expect_err("9 MiB directory asset must be rejected");
        assert!(
            matches!(&err_asset, MapError::TileFetch { message, .. } if message.contains("byte limit")),
            "expected byte-limit TileFetch for oversized asset, got {err_asset:?}"
        );

        let ok_file_url = url::Url::from_file_path(&ok_path).unwrap().to_string();
        let (ok_tile, _) =
            fetch_tile_bytes_and_decode(&ok_file_url, &sys, 2_000).expect("valid png succeeds");
        assert_eq!(&ok_tile.rgba[0..4], &ok_color);
    }

    #[test]
    fn render_snapshot_deduplicates_world_wrapped_tile_urls_and_keeps_distinct_urls_separate() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let req_counts: Arc<Mutex<HashMap<String, usize>>> = Arc::new(Mutex::new(HashMap::new()));

        let png_z0 = Arc::new(encode_solid_png(1024, 1024, [15, 160, 210, 255]));
        let mut z1_pngs: HashMap<String, Vec<u8>> = HashMap::new();
        for x in 0..2u32 {
            for y in 0..2u32 {
                z1_pngs.insert(
                    format!("/tiles/1/{x}/{y}.png"),
                    encode_solid_png(16, 16, tile_color_for_coord(1, x, y)),
                );
            }
        }
        let z1_pngs = Arc::new(z1_pngs);

        let stop_bg = Arc::clone(&stop);
        let counts_bg = Arc::clone(&req_counts);
        let png_z0_bg = Arc::clone(&png_z0);
        let z1_bg = Arc::clone(&z1_pngs);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("").to_owned();
                            *counts_bg
                                .lock()
                                .expect("lock counts")
                                .entry(path.clone())
                                .or_insert(0) += 1;
                            let body = if path == "/tiles/0/0/0.png" {
                                Some(png_z0_bg.as_slice())
                            } else {
                                z1_bg.get(&path).map(Vec::as_slice)
                            };
                            if let Some(bytes) = body {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    bytes.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(bytes);
                            } else {
                                let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            }
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let tpl = format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png");

        // 4096x256 at zoom 0 spans 16 world copies of 0/0/0.png -> must fetch only ONCE.
        let cam_z0 = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };
        let rgba_z0 =
            Map::render_snapshot_rgba(cam_z0, 4096, 256, Some(tpl.clone()), None, None, None, sys.clone())
                .expect("wide zoom-0 snapshot must succeed");
        assert_eq!(
            req_counts.lock().expect("lock counts").get("/tiles/0/0/0.png"),
            Some(&1),
            "world-wrapped 0/0/0 tile must be fetched and decoded exactly once"
        );
        for copy_x in [128usize, 1024 + 128, 2048 + 128, 3072 + 128] {
            let idx = (128 * 4096 + copy_x) * 4;
            assert_eq!(&rgba_z0[idx..idx + 4], &[15, 160, 210, 255]);
        }

        // 512x512 at zoom 1 has 4 distinct tile URLs -> each fetched once with distinct pixels.
        let cam_z1 = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let rgba_z1 = Map::render_snapshot_rgba(cam_z1, 512, 512, Some(tpl), None, None, None, sys)
            .expect("zoom-1 snapshot must succeed");
        for (x, y, px_x, px_y) in [
            (0u32, 0u32, 64usize, 64usize),
            (1, 0, 384, 64),
            (0, 1, 64, 384),
            (1, 1, 384, 384),
        ] {
            let idx = (px_y * 512 + px_x) * 4;
            assert_eq!(
                &rgba_z1[idx..idx + 4],
                &tile_color_for_coord(1, x, y),
                "distinct tile (1,{x},{y}) must retain its own pixels"
            );
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    static CANCEL_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct CancelOnFlyToApp;

    impl Component for CancelOnFlyToApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let tpl = signal(None::<String>);
            let errs = signal(0u32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("cancel_errs={}", errs.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = CANCEL_TEMPLATE.lock().expect("lock cancel template").clone();
                            tpl.set(next);
                        })
                        .child(text("StartStall")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(90.0, 0.0),
                                    zoom: 5.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("FlyEast")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(-90.0, 0.0),
                                    zoom: 5.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("FlyWest")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(-90.0, 0.0))
                        .zoom(5.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(1024))
                        .render_height(Some(512))
                        .flex_shrink_0()
                        .w(px(1024.0))
                        .h(px(512.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn fly_to_cancels_stalled_offscreen_fetches_so_new_viewport_loads_immediately() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let release_stalled = Arc::new(AtomicBool::new(false));
        let stalled_started = Arc::new(AtomicUsize::new(0));
        let east_color = [40u8, 210, 90, 255];
        let west_color = [210u8, 90, 40, 255];
        let east_png = Arc::new(encode_solid_png(8, 8, east_color));
        let west_png = Arc::new(encode_solid_png(8, 8, west_color));

        let stop_bg = Arc::clone(&stop);
        let release_bg = Arc::clone(&release_stalled);
        let stalled_bg = Arc::clone(&stalled_started);
        let east_bg = Arc::clone(&east_png);
        let west_bg = Arc::clone(&west_png);
        let handle = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let release = Arc::clone(&release_bg);
                        let stop = Arc::clone(&stop_bg);
                        let stalled = Arc::clone(&stalled_bg);
                        let east_png = Arc::clone(&east_bg);
                        let west_png = Arc::clone(&west_bg);
                        workers.push(std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
                            let tile_x = parts.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                            if tile_x < 16 && !release.load(Ordering::Acquire) {
                                stalled.fetch_add(1, Ordering::SeqCst);
                                let _ = stream.write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                                );
                                let _ = stream.flush();
                                while !release.load(Ordering::Acquire) && !stop.load(Ordering::Relaxed) {
                                    std::thread::sleep(Duration::from_millis(10));
                                }
                                return;
                            }
                            let bytes = if tile_x >= 16 { &east_png } else { &west_png };
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                bytes.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(bytes);
                        }
                    }));
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        *CANCEL_TEMPLATE.lock().expect("lock cancel template") =
            Some(format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png"));
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<CancelOnFlyToApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(1100.0), Points(700.0));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let latest_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start cancel app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *latest_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        app.wait_for("StartStall").expect("initial render");
        app.press("StartStall").expect("start west stalled fetches");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(20))
                .expect("wait for 8 stalled requests");
            if stalled_started.load(Ordering::SeqCst) >= 8 {
                break;
            }
            assert!(Instant::now() < deadline, "all 8 semaphore slots should open on west region");
        }

        // Pan to east hemisphere while west requests are STILL stalled!
        app.press("FlyEast").expect("fly east while west stalled");
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump east tiles");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 1024
                && *h == 512
                && bytes[(256 * 1024 + 512) * 4..(256 * 1024 + 512) * 4 + 4] == east_color
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "east region must render while old west requests are still stalled"
            );
        }
        app.wait_for("cancel_errs=0")
            .expect("cancelled off-screen requests must not emit stale TileError");

        // Release stalled server threads, fly back west, and verify west tiles load cleanly.
        release_stalled.store(true, Ordering::Release);
        app.press("FlyWest").expect("fly back west");
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump west recovery");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 1024
                && *h == 512
                && bytes[(256 * 1024 + 512) * 4..(256 * 1024 + 512) * 4 + 4] == west_color
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "flying back west must re-fetch and render west tiles"
            );
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    static OVERLAY_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct OverlayIsolationApp;

    impl Component for OverlayIsolationApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = signal(None::<String>);
            let errs = signal(0u32);
            let press_log = signal(String::from("none"));

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("overlay_errs={}", errs.get())))
                .child(text(move || format!("press={}", press_log.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let next = OVERLAY_TILE_TEMPLATE.lock().expect("lock overlay tpl").clone();
                            tpl.set(next);
                        })
                        .child(text("LoadOverlayMap")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(1.0)
                        .tile_url_template(tpl)
                        .markers(vec![
                            MapMarker {
                                id: "valid-lime".to_owned(),
                                position: LngLat::new(0.0, 0.0),
                                title: None,
                                color: Some("lime".to_owned()),
                            },
                            MapMarker {
                                id: "bad-color".to_owned(),
                                position: LngLat::new(20.0, 0.0),
                                title: None,
                                color: Some("not-a-valid-css-color".to_owned()),
                            },
                            MapMarker {
                                id: "bad-nan".to_owned(),
                                position: LngLat::new(f64::NAN, 0.0),
                                title: None,
                                color: Some("#ff0000".to_owned()),
                            },
                        ])
                        .polylines(vec![MapPolyline {
                            id: "bad-inf-line".to_owned(),
                            points: vec![LngLat::new(f64::INFINITY, 0.0), LngLat::new(10.0, 0.0)],
                            color: Some("#0000ff".to_owned()),
                            width: Some(3.0),
                        }])
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_marker_press(move |ev: &MapViewEvent| {
                            if let MapViewEvent::MarkerPress { id, .. } = ev {
                                press_log.set(format!("marker:{id}"));
                            }
                        })
                        .on_map_press(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::MapPress { .. }) {
                                press_log.set("map".to_owned());
                            }
                        })
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn extended_css_named_colors_match_hex_and_invalid_overlay_does_not_blank_map() {
        let vp = ViewportSize::new(64, 64).expect("valid viewport");
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 2.0,
            bearing: None,
            pitch: None,
        };
        for (named, hex) in [
            ("lime", "#00ff00"),
            ("navy", "#000080"),
            ("teal", "#008080"),
            ("rebeccapurple", "#663399"),
            ("aqua", "#00ffff"),
            ("fuchsia", "#ff00ff"),
            ("maroon", "#800000"),
            ("olive", "#808000"),
            ("silver", "#c0c0c0"),
        ] {
            let m_named = vec![MapMarker {
                id: "m".to_owned(),
                position: LngLat::new(0.0, 0.0),
                title: None,
                color: Some(named.to_owned()),
            }];
            let m_hex = vec![MapMarker {
                id: "m".to_owned(),
                position: LngLat::new(0.0, 0.0),
                title: None,
                color: Some(hex.to_owned()),
            }];
            let a =
                composite_map_rgba(vp, cam, &[], None, &[], &m_named, [0, 0, 0, 255], [0, 0, 0, 0]).unwrap();
            let b =
                composite_map_rgba(vp, cam, &[], None, &[], &m_hex, [0, 0, 0, 255], [0, 0, 0, 0]).unwrap();
            assert_eq!(a, b, "CSS Color 4 named color `{named}` must match `{hex}`");
        }

        // Invalid overlay color & non-finite coordinates must not wipe out loaded tiles or valid lime marker,
        // and filtered-out markers must not be hit-testable.
        let tile_color = [25u8, 60, 120, 255];
        let server = LocalTileServer::start(tile_color);
        *OVERLAY_TILE_TEMPLATE.lock().expect("lock overlay tpl") =
            Some(format!("  {} \n", server.url_template()));

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<OverlayIsolationApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let latest_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start overlay isolation app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *latest_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        app.wait_for("overlay_errs=3").expect(
            "invalid color marker, NaN marker, and Infinity polyline must emit 3 diagnostic TileErrors",
        );
        app.press("LoadOverlayMap")
            .expect("load whitespace-padded tile template");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump overlay map");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 256
                && *h == 256
                && bytes[0..4] == tile_color
            {
                // Marker body 4px right of center (128+4, 128) must be lime [0, 255, 0, 255].
                let idx = (128 * 256 + 132) * 4;
                assert_eq!(
                    &bytes[idx..idx + 4],
                    &[0, 255, 0, 255],
                    "valid lime marker must remain rendered alongside tiles despite sibling invalid overlays"
                );
                break;
            }
            assert!(Instant::now() < deadline, "tiles and valid overlays must render");
        }

        // Pressing the filtered-out bad-color marker's screen position (lng=20, lat=0 at zoom 1, 256x256 -> x ≈ 156.44)
        // must emit MapPress rather than MarkerPress.
        let bad_pt = lng_lat_to_screen(
            LngLat::new(20.0, 0.0),
            LngLat::new(0.0, 0.0),
            1.0,
            ViewportSize::new(256, 256).unwrap(),
        )
        .expect("project bad marker");
        app.press_at("label:Interactive Map", bad_pt.to_points())
            .expect("press filtered marker location");
        app.wait_for("press=map")
            .expect("filtered invalid marker must not intercept hits as MarkerPress");

        // Pressing the valid lime marker at center (128, 128) must still emit MarkerPress.
        app.press_at("label:Interactive Map", Point::new(Points(128.0), Points(128.0)))
            .expect("press valid lime marker");
        app.wait_for("press=marker:valid-lime")
            .expect("valid marker must still emit MarkerPress");
    }

    #[test]
    fn visible_tiles_validates_viewport_and_wrap_lng_preserves_east_boundary() {
        for bad in [
            ViewportSize {
                width: 0,
                height: 256,
            },
            ViewportSize {
                width: 256,
                height: 0,
            },
            ViewportSize {
                width: 4097,
                height: 4096,
            },
            ViewportSize {
                width: u32::MAX,
                height: u32::MAX,
            },
        ] {
            let err = visible_tiles(LngLat::default(), 22.0, bad)
                .expect_err("invalid ViewportSize must be rejected by visible_tiles");
            assert!(matches!(err, MapError::InvalidInput(_)), "got {err:?}");
        }
        assert!(
            !visible_tiles(LngLat::default(), 2.0, ViewportSize::new(4096, 4096).unwrap())
                .unwrap()
                .is_empty()
        );
        assert!(
            !visible_tiles(LngLat::default(), 4.0, ViewportSize::new(2560, 1600).unwrap())
                .unwrap()
                .is_empty()
        );

        let near_east = 180.0_f64.next_down();
        assert_eq!(wrap_lng(near_east).unwrap(), near_east);
        assert_eq!(wrap_lng(180.0).unwrap(), -180.0);
        assert_eq!(wrap_lng(-180.0).unwrap(), -180.0);
        let wrapped_up = wrap_lng(180.0_f64.next_up()).unwrap();
        assert!((-180.0..-179.9).contains(&wrapped_up), "180.next_up wrapped to {wrapped_up}");

        let (nx_near, _) = lng_lat_to_norm(LngLat::new(near_east, 0.0)).unwrap();
        assert!(nx_near < 1.0 && nx_near > 0.999_999_999, "near_east norm x={nx_near}");
        let (nx_180, _) = lng_lat_to_norm(LngLat::new(180.0, 0.0)).unwrap();
        assert_eq!(nx_180, 0.0);

        for z in [1u8, 2, 22] {
            let max_x = (1u32 << z) - 1;
            assert_eq!(
                lng_lat_to_tile(LngLat::new(near_east, 0.0), z).unwrap().x,
                max_x,
                "180.next_down must map to easternmost tile at zoom {z}"
            );
            assert_eq!(lng_lat_to_tile(LngLat::new(180.0, 0.0), z).unwrap().x, 0);
            assert_eq!(
                lng_lat_to_tile(LngLat::new(180.0_f64.next_up(), 0.0), z)
                    .unwrap()
                    .x,
                0
            );
            assert_eq!(lng_lat_to_tile(LngLat::new(-180.0, 0.0), z).unwrap().x, 0);
        }
    }

    #[test]
    fn adjacent_semitransparent_polygons_do_not_double_blend_shared_seam() {
        let vp = ViewportSize::new(512, 256).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let left_feature = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#ff000080", "stroke": "transparent" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-20.0, -10.0], [0.0, -10.0], [0.0, 10.0], [-20.0, 10.0], [-20.0, -10.0]]]
            }
        });
        let right_feature = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#ff000080", "stroke": "transparent" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, -10.0], [20.0, -10.0], [20.0, 10.0], [0.0, 10.0], [0.0, -10.0]]]
            }
        });

        let doc_lr = GeoJsonDocument::parse(
        &serde_json::json!({ "type": "FeatureCollection", "features": [left_feature.clone(), right_feature.clone()] }).to_string(),
    )
    .expect("parse LR polygons");
        let doc_rl = GeoJsonDocument::parse(
            &serde_json::json!({ "type": "FeatureCollection", "features": [right_feature, left_feature] })
                .to_string(),
        )
        .expect("parse RL polygons");

        let rgba_lr =
            composite_map_rgba(vp, cam, &[], Some(&doc_lr), &[], &[], [0, 0, 0, 0], [0, 0, 0, 0]).unwrap();
        let rgba_rl =
            composite_map_rgba(vp, cam, &[], Some(&doc_rl), &[], &[], [0, 0, 0, 0], [0, 0, 0, 0]).unwrap();
        assert_eq!(rgba_lr, rgba_rl, "adjacent polygon rendering must be order-independent");

        for x in [255usize, 256, 257] {
            let idx = (128 * 512 + x) * 4;
            assert_eq!(
                &rgba_lr[idx..idx + 4],
                &[255, 0, 0, 128],
                "pixel x={x} on or adjacent to shared meridian seam must have alpha 128 without double-blending"
            );
        }
    }

    #[test]
    fn wide_low_zoom_viewport_renders_periodic_vector_overlays_beyond_sixteen_worlds() {
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let polyline = MapPolyline {
            id: "prime".to_owned(),
            points: vec![LngLat::new(0.0, -30.0), LngLat::new(0.0, 30.0)],
            color: Some("#00ff00".to_owned()),
            width: Some(6.0),
        };
        let rgba = Map::render_snapshot_rgba(cam, 9216, 256, None, None, Some(vec![polyline]), None, sys)
            .expect("9216x256 snapshot must succeed");
        let center_x = 4608usize;
        for x in [center_x, center_x - 17 * 256, center_x + 17 * 256] {
            let idx = (128 * 9216 + x) * 4;
            assert_eq!(
                &rgba[idx..idx + 4],
                &[0, 255, 0, 255],
                "polyline must render at periodic copy x={x}"
            );
        }
    }

    #[test]
    fn placeholder_file_url_decodes_percent_encoded_utf8_and_strips_query_fragment() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sub = dir.path().join("tiles/map tiles");
        std::fs::create_dir_all(&sub).expect("create sub");
        let special_file = sub.join("中文#%.png");
        let color = [99u8, 177, 44, 255];
        std::fs::write(&special_file, encode_solid_png(8, 8, color)).expect("write special file");

        let outside_dir = tempfile::tempdir().expect("outside tempdir");
        let secret = outside_dir.path().join("secret.png");
        std::fs::write(&secret, encode_solid_png(8, 8, [255, 0, 0, 255])).expect("write secret");

        let mut paths = TrustedPaths::default();
        paths.plugin_dir = Some(dir.path().to_path_buf());
        let (caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": ["${pluginDir}/tiles"] }
        }))
        .expect("valid caps");
        let sys = System::new(
            Arc::new(Access {
                declared: caps,
                granted: None,
            }),
            None,
            paths,
            Quotas::default(),
        );

        let placeholder_url =
            "file://${pluginDir}/tiles/map%20tiles/%E4%B8%AD%E6%96%87%23%25.png?v=2#preview";
        let (tile_placeholder, _) = fetch_tile_bytes_and_decode(placeholder_url, &sys, 2_000)
            .expect("placeholder encoded URL must load");

        let abs_url = format!("{}?v=2#preview", url::Url::from_file_path(&special_file).unwrap());
        let (tile_abs, _) =
            fetch_tile_bytes_and_decode(&abs_url, &sys, 2_000).expect("absolute file URL must load");
        assert_eq!(tile_placeholder.rgba, tile_abs.rgba);
        assert_eq!(&tile_placeholder.rgba[0..4], &color);

        let escape_url = "file://${pluginDir}/tiles/../../secret.png?v=1";
        let err = fetch_tile_bytes_and_decode(escape_url, &sys, 2_000)
            .expect_err("placeholder traversal outside authorized dir must be denied");
        assert!(matches!(err, MapError::AccessDenied { .. }), "got {err:?}");
        assert_eq!(JsError::from(err).code(), Some("ERR_ACCESS_DENIED"));
    }

    static SCHEME_TEST_VALID_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);
    static SCHEME_TEST_MODE: Mutex<MapRenderMode> = Mutex::new(MapRenderMode::Raster);

    struct TemplateSchemeValidationApp;

    impl Component for TemplateSchemeValidationApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let initial = SCHEME_TEST_VALID_TEMPLATE.lock().expect("lock tpl").clone();
            let mode = *SCHEME_TEST_MODE.lock().expect("lock mode");
            let tpl = signal(initial);
            let errs = signal(0u32);
            let last_err_url = signal(String::new());

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("scheme_errs={}|{}", errs.get(), last_err_url.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            tpl.set(Some("ftp://example.com/{z}/{x}/{y}.png".to_owned()));
                        })
                        .child(text("SetInvalidScheme")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            let valid = SCHEME_TEST_VALID_TEMPLATE.lock().expect("lock tpl").clone();
                            tpl.set(valid);
                        })
                        .child(text("RestoreValidScheme")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(tpl)
                        .mode(mode)
                        .markers(vec![
                            MapMarker {
                                id: "valid-native".to_owned(),
                                position: LngLat::new(0.0, 0.0),
                                title: None,
                                color: Some("#00ff00".to_owned()),
                            },
                            MapMarker {
                                id: "bad-native-color".to_owned(),
                                position: LngLat::new(10.0, 0.0),
                                title: None,
                                color: Some("not-a-color".to_owned()),
                            },
                            MapMarker {
                                id: "bad-native-nan".to_owned(),
                                position: LngLat::new(f64::NAN, 0.0),
                                title: None,
                                color: Some("#ff0000".to_owned()),
                            },
                        ])
                        .polylines(vec![MapPolyline {
                            id: "bad-native-line".to_owned(),
                            points: vec![LngLat::new(0.0, f64::INFINITY), LngLat::new(5.0, 0.0)],
                            color: Some("#0000ff".to_owned()),
                            width: Some(2.0),
                        }])
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev
                                && url.starts_with("ftp://")
                            {
                                errs.update(|c| *c = c.saturating_add(1));
                                last_err_url.set(url.clone());
                            }
                        }),
                )
        }
    }

    #[test]
    fn invalid_tile_url_scheme_emits_error_and_native_props_exclude_invalid_overlays() {
        let tile_color = [55u8, 125, 195, 255];
        let server = LocalTileServer::start(tile_color);
        *SCHEME_TEST_VALID_TEMPLATE.lock().expect("lock tpl") = Some(server.url_template());

        for mode in [MapRenderMode::Raster, MapRenderMode::Native] {
            *SCHEME_TEST_MODE.lock().expect("lock mode") = mode;
            let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<TemplateSchemeValidationApp>());
            cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));

            let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
            let latest_native_markers: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
            let latest_native_polylines: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
            let latest_native_tile_data: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));

            let rgba_obs = Arc::clone(&latest_rgba);
            let markers_obs = Arc::clone(&latest_native_markers);
            let polylines_obs = Arc::clone(&latest_native_polylines);
            let tile_data_obs = Arc::clone(&latest_native_tile_data);

            let mut app = nsh_testing::Headless::start(cfg).expect("start scheme test app");
            app.observe(move |_, batch| {
                for item in &batch.items {
                    match item {
                        MountItem::Image {
                            source: Some(src), ..
                        } => {
                            if let Some(data) = &src.data
                                && let Some((w, h, bytes)) = data.rgba()
                            {
                                *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                            }
                        },
                        MountItem::ComponentProps { props, .. } => {
                            for (k, v) in props {
                                let val = v.clone().unwrap_or(serde_json::Value::Null);
                                if k.as_ref() == "markers" {
                                    *markers_obs.lock().expect("lock markers") = Some(val);
                                } else if k.as_ref() == "polylines" {
                                    *polylines_obs.lock().expect("lock polylines") = Some(val);
                                } else if k.as_ref() == "tileData" {
                                    *tile_data_obs.lock().expect("lock tileData") = Some(val);
                                }
                            }
                        },
                        _ => {},
                    }
                }
            });

            app.wait_for("scheme_errs=0|").expect("initial render");
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump initial tile");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((w, h, bytes)) = guard.as_ref()
                        && *w == 256
                        && *h == 256
                        && bytes[0..4] == tile_color
                    {
                        break;
                    }
                } else {
                    let td = latest_native_tile_data.lock().expect("lock td");
                    if td
                        .as_ref()
                        .and_then(|v| v.as_object())
                        .is_some_and(|m| !m.is_empty())
                    {
                        break;
                    }
                }
                assert!(Instant::now() < deadline, "initial valid tiles must load in {mode:?} mode");
            }

            if mode == MapRenderMode::Native {
                let markers_val = latest_native_markers
                    .lock()
                    .expect("lock markers")
                    .clone()
                    .expect("native markers prop");
                let arr = markers_val.as_array().expect("markers array");
                assert_eq!(arr.len(), 1, "Native props must exclude invalid markers, got {arr:?}");
                assert_eq!(arr[0]["id"], "valid-native");

                let polylines_val = latest_native_polylines
                    .lock()
                    .expect("lock polylines")
                    .clone()
                    .expect("native polylines prop");
                assert_eq!(
                    polylines_val.as_array().expect("polylines array").len(),
                    0,
                    "Native props must exclude non-finite polyline"
                );
            }

            let requests_before_invalid = server.hits.load(Ordering::Relaxed);
            app.press("SetInvalidScheme").expect("switch to ftp:// template");
            app.wait_for("scheme_errs=1|ftp://example.com/{z}/{x}/{y}.png")
                .expect("unsupported ftp:// template must emit one TileError");
            app.wait(Duration::from_millis(80))
                .expect("settle invalid template");
            assert_eq!(
                server.hits.load(Ordering::Relaxed),
                requests_before_invalid,
                "invalid scheme must not trigger new HTTP requests"
            );

            app.press("RestoreValidScheme").expect("restore valid template");
            app.wait(Duration::from_millis(120)).expect("pump restored tiles");
            app.wait_for("scheme_errs=1|ftp://example.com/{z}/{x}/{y}.png")
                .expect("restoring valid template must not emit additional scheme errors");
            if mode == MapRenderMode::Raster {
                let guard = latest_rgba.lock().expect("lock rgba");
                let (w, h, bytes) = guard.as_ref().expect("restored raster frame");
                assert_eq!((*w, *h), (256, 256));
                assert_eq!(&bytes[0..4], &tile_color);
            }
        }
    }

    #[test]
    fn huge_finite_stroke_width_and_point_radius_return_einval_without_panic() {
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };
        let huge = 2.0_f32.powi(70);

        for bad_width in [huge, f32::INFINITY, f32::NAN, 0.0, -2.0] {
            let poly = MapPolyline {
                id: "bad-w".to_owned(),
                points: vec![LngLat::new(-10.0, 0.0), LngLat::new(10.0, 0.0)],
                color: Some("#ff0000".to_owned()),
                width: Some(bad_width),
            };
            let err =
                Map::render_snapshot_rgba(cam, 256, 256, None, None, Some(vec![poly]), None, sys.clone())
                    .expect_err("invalid polyline width must fail");
            assert_eq!(err.code(), Some("EINVAL"), "width {bad_width} should return EINVAL");
        }

        let huge_geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "stroke": "#ff0000", "stroke-width": f64::from(huge) },
            "geometry": { "type": "LineString", "coordinates": [[-10.0, 0.0], [10.0, 0.0]] }
        })
        .to_string();
        let err = Map::render_snapshot_rgba(cam, 256, 256, None, None, None, Some(huge_geojson), sys.clone())
            .expect_err("huge GeoJSON stroke-width must fail");
        assert_eq!(err.code(), Some("EINVAL"));

        let huge_radius_geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#ff0000", "point-radius": f64::from(huge) },
            "geometry": { "type": "Point", "coordinates": [0.0, 0.0] }
        })
        .to_string();
        let err_r =
            Map::render_snapshot_rgba(cam, 256, 256, None, None, None, Some(huge_radius_geojson), sys)
                .expect_err("huge GeoJSON point-radius must fail");
        assert_eq!(err_r.code(), Some("EINVAL"));

        // Manually constructed GeoJsonDocument bypassing parse must also be rejected at composite_map_rgba.
        let mut manual_doc = GeoJsonDocument::parse(
            &serde_json::json!({
                "type": "LineString",
                "coordinates": [[-10.0, 0.0], [10.0, 0.0]]
            })
            .to_string(),
        )
        .expect("valid line");
        manual_doc.features[0].style.stroke_width = huge;
        let err_manual = composite_map_rgba(
            ViewportSize::new(256, 256).unwrap(),
            cam,
            &[],
            Some(&manual_doc),
            &[],
            &[],
            DEFAULT_BACKGROUND_RGBA,
            DEFAULT_GRID_RGBA,
        )
        .expect_err("manual oversized stroke_width must be rejected by compositor");
        assert!(matches!(err_manual, MapError::InvalidInput(_)));
    }

    #[test]
    fn semitransparent_polyline_merges_internal_vertex_coverage_while_distinct_polylines_still_blend() {
        let vp = ViewportSize::new(512, 256).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let line_2pt = MapPolyline {
            id: "two".to_owned(),
            points: vec![LngLat::new(-30.0, 0.0), LngLat::new(30.0, 0.0)],
            color: Some("#ff000080".to_owned()),
            width: Some(6.0),
        };
        let line_3pt = MapPolyline {
            id: "three".to_owned(),
            points: vec![
                LngLat::new(-30.0, 0.0),
                LngLat::new(0.0, 0.0),
                LngLat::new(30.0, 0.0),
            ],
            color: Some("#ff000080".to_owned()),
            width: Some(6.0),
        };

        let rgba_2pt = composite_map_rgba(
            vp,
            cam,
            &[],
            None,
            std::slice::from_ref(&line_2pt),
            &[],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        )
        .expect("render 2pt polyline");
        let rgba_3pt = composite_map_rgba(vp, cam, &[], None, &[line_3pt], &[], [0, 0, 0, 0], [0, 0, 0, 0])
            .expect("render 3pt polyline");
        assert_eq!(
            rgba_2pt, rgba_3pt,
            "adding collinear internal vertex must produce identical RGBA buffer without double-blending"
        );

        let center_idx = (128 * 512 + 256) * 4;
        assert_eq!(
            &rgba_3pt[center_idx..center_idx + 4],
            &[255, 0, 0, 128],
            "shared internal vertex must retain single alpha 128"
        );

        // Two separate overlapping polylines must still blend over each other (alpha 128 over 128 -> 192).
        let rgba_two_lines = composite_map_rgba(
            vp,
            cam,
            &[],
            None,
            &[line_2pt.clone(), line_2pt],
            &[],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        )
        .expect("render two overlapping polylines");
        assert_eq!(
            &rgba_two_lines[center_idx..center_idx + 4],
            &[255, 0, 0, 192],
            "distinct overlapping polylines must still accumulate alpha to 192"
        );
    }

    #[test]
    fn four_arg_rgb_and_hsl_geojson_colors_respect_explicit_fill_opacity_in_raster() {
        let vp = ViewportSize::new(128, 128).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let center_idx = (64 * 128 + 64) * 4;
        for fill in ["rgb(255, 0, 0, 0.25)", "hsl(0, 100%, 50%, 0.25)"] {
            for (opacity, expected_alpha) in
                [(None, 64u8), (Some(0.0), 0), (Some(0.5), 128), (Some(1.0), 255)]
            {
                let mut props = serde_json::Map::new();
                props.insert("fill".to_owned(), serde_json::Value::String(fill.to_owned()));
                props.insert("stroke".to_owned(), serde_json::Value::String("transparent".to_owned()));
                if let Some(op) = opacity {
                    props.insert("fill-opacity".to_owned(), serde_json::json!(op));
                }
                let doc = GeoJsonDocument::parse(
                &serde_json::json!({
                    "type": "Feature",
                    "properties": props,
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0], [-20.0, -20.0]]]
                    }
                })
                .to_string(),
            )
            .expect("parse 4-arg rgb/hsl GeoJSON");
                let rgba = composite_map_rgba(vp, cam, &[], Some(&doc), &[], &[], [0, 0, 0, 0], [0, 0, 0, 0])
                    .unwrap();
                let px = &rgba[center_idx..center_idx + 4];
                if expected_alpha == 0 {
                    assert_eq!(px, &[0, 0, 0, 0], "{fill} with opacity {opacity:?}");
                } else {
                    assert_eq!(px[0], 255, "{fill} red channel");
                    assert_eq!(px[1], 0, "{fill} green channel");
                    assert_eq!(px[2], 0, "{fill} blue channel");
                    assert!(
                        px[3].abs_diff(expected_alpha) <= 1,
                        "{fill} with opacity {opacity:?}: expected alpha ~{expected_alpha}, got {}",
                        px[3]
                    );
                }
            }
        }
    }

    static LAST_SCROLL_Y: AtomicI32 = AtomicI32::new(0);

    struct ScrollWheelRoutingApp;

    impl Component for ScrollWheelRoutingApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let interactive = signal(false);
            let mode = signal(MapRenderMode::Raster);
            let map_ref = component_ref::<MapView>();
            let region_count = signal(0u32);
            let last_zoom = signal(2.0_f64);
            let scroll_y = signal(0i32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || {
                    format!(
                        "scroll={}|regions={}|zoom={:.1}|interactive={}|mode={:?}",
                        scroll_y.get(),
                        region_count.get(),
                        last_zoom.get(),
                        interactive.get(),
                        mode.get()
                    )
                }))
                .child(
                    view()
                        .flex_row()
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || interactive.update(|v| *v = !*v))
                                .child(text("ToggleInteractive")),
                        )
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || {
                                    mode.update(|m| {
                                        *m = if *m == MapRenderMode::Raster {
                                            MapRenderMode::Native
                                        } else {
                                            MapRenderMode::Raster
                                        };
                                    });
                                })
                                .child(text("ToggleMode")),
                        ),
                )
                .child(
                    scroll()
                        .flex_1()
                        .w_full()
                        .on_scroll(move |ev: &ScrollEvent| {
                            let y = ev.offset.y.0.round() as i32;
                            LAST_SCROLL_Y.store(y, Ordering::SeqCst);
                            scroll_y.set(y);
                        })
                        .child(
                            view()
                                .flex_col()
                                .w_full()
                                .child(
                                    map_view()
                                        .component_ref(&map_ref)
                                        .center(LngLat::new(0.0, 0.0))
                                        .zoom(2.0)
                                        .interactive(interactive)
                                        .mode(mode)
                                        .render_width(Some(300))
                                        .render_height(Some(240))
                                        .flex_shrink_0()
                                        .w(px(300.0))
                                        .h(px(240.0))
                                        .on_region_change(move |ev: &MapViewEvent| {
                                            if let MapViewEvent::RegionChange { camera } = ev {
                                                region_count.update(|c| *c = c.saturating_add(1));
                                                last_zoom.set(camera.zoom);
                                            }
                                        }),
                                )
                                .child(view().w_full().h(px(1200.0)).flex_shrink_0()),
                        ),
                )
        }
    }

    #[test]
    fn wheel_routing_passes_to_parent_scroll_when_noninteractive_and_avoids_rust_wheel_in_native_mode() {
        LAST_SCROLL_Y.store(0, Ordering::SeqCst);
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<ScrollWheelRoutingApp>());
        cfg.environment.os = nsh_core::platform::Os::Linux;
        cfg.viewport = nsh_core::geometry::Size::new(Points(400.0), Points(360.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start scroll wheel routing app");
        app.wait_for("scroll=0|regions=0|zoom=2.0|interactive=false|mode=Raster")
            .expect("initial state");

        // 1. interactive=false in Raster: wheel over MapView must scroll parent and NOT zoom map.
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(80.0)))
            .expect("wheel while non-interactive");
        app.wait(Duration::from_millis(60)).expect("settle scroll");
        let scroll_after_first = LAST_SCROLL_Y.load(Ordering::SeqCst);
        assert!(
            scroll_after_first > 0,
            "non-interactive Raster map must let wheel scroll parent container (scroll_y={scroll_after_first})"
        );
        app.wait_for(&format!(
            "scroll={scroll_after_first}|regions=0|zoom=2.0|interactive=false|mode=Raster"
        ))
        .expect("non-interactive Raster map must not zoom on wheel");

        // 2. Toggle interactive=true in Raster: wheel over MapView must zoom map and NOT scroll parent.
        app.press("ToggleInteractive").expect("enable interactive");
        app.wait_for(&format!(
            "scroll={scroll_after_first}|regions=0|zoom=2.0|interactive=true|mode=Raster"
        ))
        .expect("interactive enabled");
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(-120.0)))
            .expect("wheel zoom while interactive");
        app.wait_for(&format!(
            "scroll={scroll_after_first}|regions=1|zoom=3.0|interactive=true|mode=Raster"
        ))
        .expect("interactive Raster map must zoom and consume wheel without scrolling parent");

        // 3. Toggle interactive=false again: wheel over MapView must resume scrolling parent.
        app.press("ToggleInteractive").expect("disable interactive again");
        app.wait_for(&format!(
            "scroll={scroll_after_first}|regions=1|zoom=3.0|interactive=false|mode=Raster"
        ))
        .expect("interactive disabled again");
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(80.0)))
            .expect("wheel while non-interactive again");
        app.wait(Duration::from_millis(60)).expect("settle second scroll");
        let scroll_after_second = LAST_SCROLL_Y.load(Ordering::SeqCst);
        assert!(
            scroll_after_second > scroll_after_first,
            "disabling interactive must restore parent scrolling ({scroll_after_second} > {scroll_after_first})"
        );
        app.wait_for(&format!(
            "scroll={scroll_after_second}|regions=1|zoom=3.0|interactive=false|mode=Raster"
        ))
        .expect("map must remain at zoom 3.0 with regions=1 after re-disabling interactive");

        // 4. Native mode with interactive=true: Rust on_wheel must NOT be mounted (zero Rust RegionChange on wheel).
        app.press("ToggleInteractive").expect("re-enable interactive");
        app.press("ToggleMode").expect("switch to Native mode");
        app.wait_for(&format!(
            "scroll={scroll_after_second}|regions=1|zoom=3.0|interactive=true|mode=Native"
        ))
        .expect("Native mode active");
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(-120.0)))
            .expect("wheel in Native mode");
        app.wait(Duration::from_millis(60)).expect("settle native wheel");
        let scroll_after_native = LAST_SCROLL_Y.load(Ordering::SeqCst);
        assert!(
            app.shows(&format!(
                "scroll={scroll_after_native}|regions=1|zoom=3.0|interactive=true|mode=Native"
            )),
            "Native mode must not trigger duplicate Rust on_wheel RegionChange"
        );
    }

    static GEOJSON_SYNC_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);
    static GEOJSON_SYNC_MODE: Mutex<MapRenderMode> = Mutex::new(MapRenderMode::Raster);

    struct GeoJsonValidationSyncApp;

    impl Component for GeoJsonValidationSyncApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let valid_geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#00ff00", "fill-opacity": 1.0, "stroke": "transparent" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0], [-30.0, -30.0]]]
            }
        })
        .to_string();
            let invalid_geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "not-a-color", "stroke": "transparent" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0], [-30.0, -30.0]]]
            }
        })
        .to_string();
            let valid_for_restore = valid_geojson.clone();
            let geo = signal(Some(valid_geojson));
            let errs = signal(0u32);
            let tpl = GEOJSON_SYNC_TILE_TEMPLATE.lock().expect("lock tpl").clone();
            let mode = *GEOJSON_SYNC_MODE.lock().expect("lock mode");

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("gj_errs={}", errs.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || geo.set(Some(invalid_geojson.clone())))
                        .child(text("SetInvalidGeoJson")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || geo.set(Some(valid_for_restore.clone())))
                        .child(text("RestoreValidGeoJson")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(1.0)
                        .tile_url_template(tpl)
                        .geojson(geo)
                        .mode(mode)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev
                                && url == "geojson"
                            {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn invalid_geojson_style_clears_overlay_in_both_raster_and_native_modes() {
        let tile_color = [30u8, 80, 160, 255];
        let server = LocalTileServer::start(tile_color);
        *GEOJSON_SYNC_TILE_TEMPLATE.lock().expect("lock tpl") = Some(server.url_template());

        for mode in [MapRenderMode::Raster, MapRenderMode::Native] {
            *GEOJSON_SYNC_MODE.lock().expect("lock mode") = mode;
            let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<GeoJsonValidationSyncApp>());
            cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));

            let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
            let latest_native_geojson: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
            let rgba_obs = Arc::clone(&latest_rgba);
            let gj_obs = Arc::clone(&latest_native_geojson);

            let mut app = nsh_testing::Headless::start(cfg).expect("start geojson sync app");
            app.observe(move |_, batch| {
                for item in &batch.items {
                    match item {
                        MountItem::Image {
                            source: Some(src), ..
                        } => {
                            if let Some(data) = &src.data
                                && let Some((w, h, bytes)) = data.rgba()
                            {
                                *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                            }
                        },
                        MountItem::ComponentProps { props, .. } => {
                            for (k, v) in props {
                                if k.as_ref() == "geojson" {
                                    *gj_obs.lock().expect("lock gj") =
                                        Some(v.clone().unwrap_or(serde_json::Value::Null));
                                }
                            }
                        },
                        _ => {},
                    }
                }
            });

            app.wait_for("gj_errs=0").expect("initial valid GeoJSON");
            let center_idx = (128 * 256 + 128) * 4;
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                app.wait(Duration::from_millis(30))
                    .expect("pump initial valid geojson");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((w, h, bytes)) = guard.as_ref()
                        && *w == 256
                        && *h == 256
                        && bytes[0..4] == tile_color
                        && bytes[center_idx..center_idx + 4] == [0, 255, 0, 255]
                    {
                        break;
                    }
                } else if latest_native_geojson
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_string)
                {
                    break;
                }
                assert!(Instant::now() < deadline, "valid GeoJSON must appear in {mode:?}");
            }

            // Switch to invalid GeoJSON style -> TileError emitted, Raster restores tile color, Native receives null.
            app.press("SetInvalidGeoJson").expect("set invalid geojson");
            app.wait_for("gj_errs=1")
                .expect("invalid GeoJSON must emit TileError");
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump invalid geojson");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((_, _, bytes)) = guard.as_ref()
                        && bytes[center_idx..center_idx + 4] == tile_color
                    {
                        break;
                    }
                } else if latest_native_geojson
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_null)
                {
                    break;
                }
                assert!(Instant::now() < deadline, "invalid GeoJSON must clear overlay in {mode:?}");
            }

            // Restore valid GeoJSON -> overlay reappears cleanly in both modes.
            app.press("RestoreValidGeoJson").expect("restore valid geojson");
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                app.wait(Duration::from_millis(30))
                    .expect("pump restored geojson");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((_, _, bytes)) = guard.as_ref()
                        && bytes[center_idx..center_idx + 4] == [0, 255, 0, 255]
                    {
                        break;
                    }
                } else if latest_native_geojson
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_string)
                {
                    break;
                }
                assert!(Instant::now() < deadline, "restored valid GeoJSON must render in {mode:?}");
            }
        }
    }

    #[test]
    fn spiraling_16801_vertex_polyline_renders_within_geometry_budget_without_overflow() {
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };

        // 4,200 loops of [90, 180, -90, 0] starting from (0, 0) = 16,801 valid vertices.
        let mut points = Vec::with_capacity(16_801);
        points.push(LngLat::new(0.0, 0.0));
        for _ in 0..4_200 {
            points.push(LngLat::new(90.0, 0.0));
            points.push(LngLat::new(180.0, 0.0));
            points.push(LngLat::new(-90.0, 0.0));
            points.push(LngLat::new(0.0, 0.0));
        }
        assert_eq!(points.len(), 16_801);

        let spiral_poly = MapPolyline {
            id: "spiral".to_owned(),
            points: points.clone(),
            color: Some("#ff000080".to_owned()),
            width: Some(4.0),
        };
        let rgba =
            Map::render_snapshot_rgba(cam, 256, 256, None, None, Some(vec![spiral_poly]), None, sys.clone())
                .expect("16,801-vertex spiraling polyline must render cleanly without capacity overflow");
        assert_eq!(rgba.len(), 256 * 256 * 4);

        // Same spiraling LineString via GeoJSON must also render cleanly.
        let coords: Vec<[f64; 2]> = points.iter().map(|p| [p.lng, p.lat]).collect();
        let geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "stroke": "#ff000080", "stroke-width": 4.0 },
            "geometry": { "type": "LineString", "coordinates": coords }
        })
        .to_string();
        let rgba_gj = Map::render_snapshot_rgba(cam, 256, 256, None, None, None, Some(geojson), sys.clone())
            .expect("16,801-vertex GeoJSON LineString must render cleanly");
        assert_eq!(rgba_gj.len(), 256 * 256 * 4);

        // Semi-transparent single spiraling polyline must still merge coverage cleanly (alpha 128 on transparent bg).
        let spiral_transparent = composite_map_rgba(
            ViewportSize::new(256, 256).unwrap(),
            cam,
            &[],
            None,
            &[MapPolyline {
                id: "spiral-alpha".to_owned(),
                points,
                color: Some("#ff000080".to_owned()),
                width: Some(6.0),
            }],
            &[],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        )
        .expect("composite spiraling polyline");
        let center_idx = (128 * 256 + 128) * 4;
        assert_eq!(
            &spiral_transparent[center_idx..center_idx + 4],
            &[255, 0, 0, 128],
            "single spiraling polyline must merge coverage without double-blending"
        );

        // Subsequent normal snapshot must continue rendering normally.
        let normal = Map::render_snapshot_rgba(cam, 128, 128, None, None, None, None, sys)
            .expect("subsequent snapshot must succeed");
        assert_eq!(normal.len(), 128 * 128 * 4);
    }

    static UNDERFLOW_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);
    static UNDERFLOW_MODE: Mutex<MapRenderMode> = Mutex::new(MapRenderMode::Raster);

    struct GeoJsonUnderflowApp;

    impl Component for GeoJsonUnderflowApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let valid_geojson = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#00ff00", "fill-opacity": 1.0, "stroke": "transparent" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0], [-30.0, -30.0]]]
            }
        })
        .to_string();
            let tiny_width = serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#00ff00", "fill-opacity": 1.0, "stroke-width": 1e-50 },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0], [-30.0, -30.0]]]
            }
        })
        .to_string();
            let tiny_radius = serde_json::json!({
                "type": "Feature",
                "properties": { "fill": "#00ff00", "fill-opacity": 1.0, "point-radius": 1e-50 },
                "geometry": { "type": "Point", "coordinates": [0.0, 0.0] }
            })
            .to_string();
            let valid_restore = valid_geojson.clone();
            let geo = signal(Some(valid_geojson));
            let errs = signal(0u32);
            let tpl = UNDERFLOW_TILE_TEMPLATE.lock().expect("lock tpl").clone();
            let mode = *UNDERFLOW_MODE.lock().expect("lock mode");

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("underflow_errs={}", errs.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || geo.set(Some(tiny_width.clone())))
                        .child(text("SetTinyWidth")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || geo.set(Some(tiny_radius.clone())))
                        .child(text("SetTinyRadius")),
                )
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || geo.set(Some(valid_restore.clone())))
                        .child(text("RestoreValid")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(1.0)
                        .tile_url_template(tpl)
                        .geojson(geo)
                        .markers(vec![MapMarker {
                            id: "keep-pin".to_owned(),
                            position: LngLat::new(-60.0, 0.0),
                            title: None,
                            color: Some("#ffff00".to_owned()),
                        }])
                        .mode(mode)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev
                                && url == "geojson"
                            {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn geojson_f32_underflow_stroke_width_and_point_radius_rejected_and_isolated() {
        for raw in [
            r#"{"type":"Feature","properties":{"stroke-width":1e-50},"geometry":{"type":"LineString","coordinates":[[0,0],[1,1]]}}"#,
            r#"{"type":"Feature","properties":{"point-radius":1e-50},"geometry":{"type":"Point","coordinates":[0,0]}}"#,
        ] {
            let err = Map::validate_geojson(raw.to_owned())
                .expect_err("1e-50 must be rejected by validate_geojson");
            assert_eq!(err.code(), Some("EINVAL"));
        }

        let tile_color = [45u8, 95, 175, 255];
        let server = LocalTileServer::start(tile_color);
        *UNDERFLOW_TILE_TEMPLATE.lock().expect("lock tpl") = Some(server.url_template());

        for mode in [MapRenderMode::Raster, MapRenderMode::Native] {
            *UNDERFLOW_MODE.lock().expect("lock mode") = mode;
            let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<GeoJsonUnderflowApp>());
            cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));

            let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
            let latest_native_gj: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
            let rgba_obs = Arc::clone(&latest_rgba);
            let gj_obs = Arc::clone(&latest_native_gj);

            let mut app = nsh_testing::Headless::start(cfg).expect("start underflow app");
            app.observe(move |_, batch| {
                for item in &batch.items {
                    match item {
                        MountItem::Image {
                            source: Some(src), ..
                        } => {
                            if let Some(data) = &src.data
                                && let Some((w, h, bytes)) = data.rgba()
                            {
                                *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                            }
                        },
                        MountItem::ComponentProps { props, .. } => {
                            for (k, v) in props {
                                if k.as_ref() == "geojson" {
                                    *gj_obs.lock().expect("lock gj") =
                                        Some(v.clone().unwrap_or(serde_json::Value::Null));
                                }
                            }
                        },
                        _ => {},
                    }
                }
            });

            let center_idx = (128 * 256 + 128) * 4;
            app.wait_for("underflow_errs=0").expect("initial valid");
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump initial");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((w, h, bytes)) = guard.as_ref()
                        && *w == 256
                        && *h == 256
                        && bytes[0..4] == tile_color
                        && bytes[center_idx..center_idx + 4] == [0, 255, 0, 255]
                    {
                        break;
                    }
                } else if latest_native_gj
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_string)
                {
                    break;
                }
                assert!(Instant::now() < deadline);
            }

            // Dynamic stroke-width: 1e-50 -> 1 TileError, tiles preserved, Native geojson cleared.
            app.press("SetTinyWidth").expect("set 1e-50 stroke-width");
            app.wait_for("underflow_errs=1")
                .expect("1e-50 stroke-width emits TileError");
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump tiny width");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((w, h, bytes)) = guard.as_ref()
                        && *w == 256
                        && *h == 256
                        && bytes[center_idx..center_idx + 4] == tile_color
                    {
                        break;
                    }
                } else if latest_native_gj
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_null)
                {
                    break;
                }
                assert!(Instant::now() < deadline);
            }

            // Dynamic point-radius: 1e-50 -> second TileError, tiles still preserved, Native geojson stays null.
            app.press("SetTinyRadius").expect("set 1e-50 point-radius");
            app.wait_for("underflow_errs=2")
                .expect("1e-50 point-radius emits TileError");

            // Restore valid GeoJSON -> green polygon returns in both modes.
            app.press("RestoreValid").expect("restore valid");
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump restore");
                if mode == MapRenderMode::Raster {
                    let guard = latest_rgba.lock().expect("lock rgba");
                    if let Some((_, _, bytes)) = guard.as_ref()
                        && bytes[center_idx..center_idx + 4] == [0, 255, 0, 255]
                    {
                        break;
                    }
                } else if latest_native_gj
                    .lock()
                    .expect("lock gj")
                    .as_ref()
                    .is_some_and(serde_json::Value::is_string)
                {
                    break;
                }
                assert!(Instant::now() < deadline);
            }
        }
    }

    struct PeriodicMarkerApp;

    impl Component for PeriodicMarkerApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let hits = signal(0u32);
            let last_id = signal(String::from("none"));

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("hits={}|id={}", hits.get(), last_id.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .markers(vec![MapMarker {
                            id: "prime-pin".to_owned(),
                            position: LngLat::new(0.0, 0.0),
                            title: None,
                            color: Some("#00ff00".to_owned()),
                        }])
                        .render_width(Some(768))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(768.0))
                        .h(px(256.0))
                        .on_marker_press(move |ev: &MapViewEvent| {
                            if let MapViewEvent::MarkerPress { id, .. } = ev {
                                hits.update(|c| *c = c.saturating_add(1));
                                last_id.set(id.clone());
                            }
                        }),
                )
        }
    }

    #[test]
    fn periodic_markers_and_geojson_points_render_and_hit_test_across_all_world_copies() {
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };
        let marker = MapMarker {
            id: "prime-pin".to_owned(),
            position: LngLat::new(0.0, 0.0),
            title: None,
            color: Some("#00ff00".to_owned()),
        };
        let rgba_markers = Map::render_snapshot_rgba(
            cam,
            768,
            256,
            None,
            Some(vec![marker.clone()]),
            None,
            None,
            sys.clone(),
        )
        .expect("768x256 marker snapshot");
        for x in [128usize, 384, 640] {
            // 4px right of pin center sits inside the colored marker body (radius 7, inner white dot radius 2.5).
            let idx = (128 * 768 + (x + 4)) * 4;
            assert_eq!(
                &rgba_markers[idx..idx + 4],
                &[0, 255, 0, 255],
                "marker must render at periodic world copy x={x}"
            );
        }

        for gj in [
        serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#ff0000", "fill-opacity": 1.0, "stroke": "transparent", "point-radius": 6.0 },
            "geometry": { "type": "Point", "coordinates": [0.0, 0.0] }
        })
        .to_string(),
        serde_json::json!({
            "type": "Feature",
            "properties": { "fill": "#ff0000", "fill-opacity": 1.0, "stroke": "transparent", "point-radius": 6.0 },
            "geometry": { "type": "MultiPoint", "coordinates": [[0.0, 0.0]] }
        })
        .to_string(),
    ] {
        let rgba_pt = Map::render_snapshot_rgba(cam, 768, 256, None, None, None, Some(gj), sys.clone())
            .expect("768x256 GeoJSON point snapshot");
        for x in [128usize, 384, 640] {
            let idx = (128 * 768 + x) * 4;
            assert_eq!(
                &rgba_pt[idx..idx + 4],
                &[255, 0, 0, 255],
                "GeoJSON point must render at periodic world copy x={x}"
            );
        }
    }

        let vp = ViewportSize::new(768, 256).unwrap();
        for x in [128.0, 384.0, 640.0] {
            let hit =
                hit_test_markers(ScreenPoint::new(x, 128.0), std::slice::from_ref(&marker), cam, vp, 14.0)
                    .expect("hit_test_markers");
            assert_eq!(hit.map(|m| m.id.as_str()), Some("prime-pin"), "hit test at x={x}");
        }

        // Headless press_at across all three world copies.
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<PeriodicMarkerApp>());
        cfg.viewport = nsh_core::geometry::Size::new(Points(800.0), Points(320.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start periodic marker app");
        app.wait_for("hits=0|id=none").expect("initial render");
        for (idx, x) in [128.0_f32, 384.0, 640.0].into_iter().enumerate() {
            app.press_at("label:Interactive Map", Point::new(Points(x), Points(128.0)))
                .expect("press periodic marker copy");
            app.wait_for(&format!("hits={}|id=prime-pin", idx + 1))
                .expect("all three periodic marker copies must emit MarkerPress");
        }
    }

    #[test]
    fn full_360_degree_longitude_polygon_matches_midpoint_split_across_rotations_and_reversal() {
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };

        let make_poly = |ring: Vec<[f64; 2]>| {
            serde_json::json!({
                "type": "Feature",
                "properties": { "fill": "#ff0000", "fill-opacity": 1.0, "stroke": "transparent" },
                "geometry": { "type": "Polygon", "coordinates": [ring] }
            })
            .to_string()
        };

        let direct = make_poly(vec![
            [-180.0, -20.0],
            [180.0, -20.0],
            [180.0, 20.0],
            [-180.0, 20.0],
            [-180.0, -20.0],
        ]);
        let midpoint = make_poly(vec![
            [-180.0, -20.0],
            [0.0, -20.0],
            [180.0, -20.0],
            [180.0, 20.0],
            [0.0, 20.0],
            [-180.0, 20.0],
            [-180.0, -20.0],
        ]);
        let reversed = make_poly(vec![
            [-180.0, -20.0],
            [-180.0, 20.0],
            [180.0, 20.0],
            [180.0, -20.0],
            [-180.0, -20.0],
        ]);
        let rotated = make_poly(vec![
            [180.0, 20.0],
            [-180.0, 20.0],
            [-180.0, -20.0],
            [180.0, -20.0],
            [180.0, 20.0],
        ]);

        let rgba_direct =
            Map::render_snapshot_rgba(cam, 512, 256, None, None, None, Some(direct), sys.clone())
                .expect("direct full-360 polygon");
        let rgba_mid =
            Map::render_snapshot_rgba(cam, 512, 256, None, None, None, Some(midpoint), sys.clone())
                .expect("midpoint-split full-360 polygon");
        let rgba_rev =
            Map::render_snapshot_rgba(cam, 512, 256, None, None, None, Some(reversed), sys.clone())
                .expect("reversed full-360 polygon");
        let rgba_rot = Map::render_snapshot_rgba(cam, 512, 256, None, None, None, Some(rotated), sys)
            .expect("rotated full-360 polygon");

        assert_eq!(rgba_direct, rgba_mid, "direct [-180,180] band must match midpoint-split band");
        assert_eq!(rgba_direct, rgba_rev, "reversed ring must match direct band");
        assert_eq!(rgba_direct, rgba_rot, "rotated ring must match direct band");

        // Center row (lat 0) across full width must be filled red; top row (lat ~66°) must remain background.
        for x in [10usize, 260, 500] {
            let mid_idx = (128 * 512 + x) * 4;
            assert_eq!(&rgba_direct[mid_idx..mid_idx + 4], &[255, 0, 0, 255]);
            let top_idx = (8 * 512 + x) * 4;
            assert_eq!(&rgba_direct[top_idx..top_idx + 4], &DEFAULT_BACKGROUND_RGBA);
        }
    }

    struct NativeEchoAckApp;

    impl Component for NativeEchoAckApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let regions = signal(0u32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("echo_regions={}", regions.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(45.0, 0.0),
                                    zoom: 5.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("ExternalFlyTo")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .mode(MapRenderMode::Native)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::RegionChange { .. }) {
                                regions.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn native_map_view_echoes_ack_seq_for_local_gesture_and_omits_it_for_external_fly_to() {
        let cfg = EngineConfig::new(nsh_testing::windowed_root::<NativeEchoAckApp>());
        let native_id: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
        let camera_props: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let id_obs = Arc::clone(&native_id);
        let cam_obs = Arc::clone(&camera_props);

        let mut app = nsh_testing::Headless::start(cfg).expect("start echo ack app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                match item {
                    MountItem::Component { id, name } if name.as_ref() == "nsh-map.mapview" => {
                        *id_obs.lock().expect("lock id") = Some(*id);
                    },
                    MountItem::ComponentProps { props, .. } => {
                        for (k, v) in props {
                            if k.as_ref() == "camera"
                                && let Some(val) = v
                            {
                                cam_obs.lock().expect("lock cam").push(val.clone());
                            }
                        }
                    },
                    _ => {},
                }
            }
        });

        app.wait_for("echo_regions=0").expect("initial render");
        let view_id = native_id.lock().expect("lock id").expect("native component id");

        // Simulate WebView emitting regionChange with _nshSeq: 7 -> host must echo _nshAckSeq: 7.
        app.native_event(
            &format!("view:{view_id}"),
            "regionChange",
            serde_json::json!({
                "center": { "lng": 10.0, "lat": 5.0 },
                "zoom": 3.0,
                "bearing": null,
                "pitch": null,
                "_nshSeq": 7
            }),
        )
        .expect("dispatch native regionChange with _nshSeq");
        app.wait_for("echo_regions=1").expect("regionChange processed");
        {
            let cams = camera_props.lock().expect("lock cam");
            let last = cams.last().expect("echoed camera prop");
            assert_eq!(last.get("_nshAckSeq").and_then(|v| v.as_u64()), Some(7));
        }

        // Trigger genuine external flyTo -> camera prop must NOT include _nshAckSeq and must include _nshExtSeq.
        app.press("ExternalFlyTo").expect("press ExternalFlyTo");
        app.wait_for("echo_regions=2")
            .expect("flyTo emitted RegionChange");
        {
            let cams = camera_props.lock().expect("lock cam");
            let last = cams.last().expect("external flyTo camera prop");
            assert!(
                last.get("_nshAckSeq").is_none(),
                "external flyTo must not set _nshAckSeq: {last}"
            );
            assert!(last.get("_nshExtSeq").is_some(), "external flyTo must set _nshExtSeq: {last}");
            assert_eq!(last["zoom"], 5.0);
        }
    }

    struct DirectNativeBuilderAssetApp;

    impl Component for DirectNativeBuilderAssetApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let errs = signal(0u32);
            let last_err_url = signal(String::new());

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("direct_errs={}|{}", errs.get(), last_err_url.get())))
                .child(
                    native_map_view()
                        .camera(MapCamera {
                            center: LngLat::new(0.0, 0.0),
                            zoom: 0.0,
                            bearing: None,
                            pitch: None,
                        })
                        .tile_url_template("asset:/tiles/{z}/{x}/{y}.png".to_owned())
                        .on_tile_error(move |url, _msg| {
                            errs.update(|c| *c = c.saturating_add(1));
                            last_err_url.set(url.to_owned());
                        })
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0)),
                )
        }
    }

    struct StandardNativeAssetApp;

    impl Component for StandardNativeAssetApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let errs = signal(0u32);
            let last_err_url = signal(String::new());

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("std_errs={}|{}", errs.get(), last_err_url.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(Some("asset:/tiles/{z}/{x}/{y}.png".to_owned()))
                        .mode(MapRenderMode::Native)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev {
                                errs.update(|c| *c = c.saturating_add(1));
                                last_err_url.set(url.clone());
                            }
                        }),
                )
        }
    }

    #[test]
    fn native_map_view_builder_loads_bundled_asset_tiles_and_reports_missing_assets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tile_path = dir.path().join("tiles/0/0/0.png");
        std::fs::create_dir_all(tile_path.parent().unwrap()).expect("create tiles dir");
        std::fs::write(&tile_path, encode_solid_png(16, 16, [22, 188, 99, 255])).expect("write asset png");

        // 1. Both standard MapView(Native) and direct native_map_view() load identical asset:/ tileData.
        let capture_tile_data = |cfg: EngineConfig| -> (bool, String) {
            let host_managed: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));
            let tile_data_val: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let hm_obs = Arc::clone(&host_managed);
            let td_obs = Arc::clone(&tile_data_val);
            let mut app = nsh_testing::Headless::start(cfg).expect("start native asset app");
            app.observe(move |_, batch| {
                for item in &batch.items {
                    if let MountItem::ComponentProps { props, .. } = item {
                        for (k, v) in props {
                            if k.as_ref() == "hostManagedTiles"
                                && let Some(serde_json::Value::Bool(b)) = v
                            {
                                *hm_obs.lock().expect("lock hm") = *b;
                            } else if k.as_ref() == "tileData"
                                && let Some(serde_json::Value::Object(map)) = v
                                && let Some(serde_json::Value::String(data_url)) =
                                    map.get("asset:/tiles/0/0/0.png")
                            {
                                *td_obs.lock().expect("lock td") = Some(data_url.clone());
                            }
                        }
                    }
                }
            });
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                app.wait(Duration::from_millis(30)).expect("pump asset load");
                if let Some(url) = tile_data_val.lock().expect("lock td").clone() {
                    return (*host_managed.lock().expect("lock hm"), url);
                }
                assert!(Instant::now() < deadline, "asset:/tiles/0/0/0.png must populate tileData");
            }
        };

        let mut cfg_std = EngineConfig::new(nsh_testing::windowed_root::<StandardNativeAssetApp>());
        cfg_std.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
            dir.path().to_path_buf(),
            Vec::new(),
        )));
        let (std_hm, std_data_url) = capture_tile_data(cfg_std);

        let mut cfg_direct = EngineConfig::new(nsh_testing::windowed_root::<DirectNativeBuilderAssetApp>());
        cfg_direct.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
            dir.path().to_path_buf(),
            Vec::new(),
        )));
        let (direct_hm, direct_data_url) = capture_tile_data(cfg_direct);

        assert!(std_hm && direct_hm, "both Native entry points must enable hostManagedTiles");
        assert!(direct_data_url.starts_with("data:image/png;base64,"));
        assert_eq!(
            direct_data_url, std_data_url,
            "native_map_view() and MapView(Native) must deliver identical bundled asset PNG data URLs"
        );

        // 2. Delete the asset tile -> both entry points report the missing asset via error callback.
        std::fs::remove_file(&tile_path).expect("remove tile asset");

        let mut cfg_std_missing = EngineConfig::new(nsh_testing::windowed_root::<StandardNativeAssetApp>());
        cfg_std_missing.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
            dir.path().to_path_buf(),
            Vec::new(),
        )));
        let mut app_std = nsh_testing::Headless::start(cfg_std_missing).expect("start std missing");
        app_std
            .wait_for("std_errs=1|asset:/tiles/0/0/0.png")
            .expect("MapView(Native) must report missing asset tile");

        let mut cfg_direct_missing =
            EngineConfig::new(nsh_testing::windowed_root::<DirectNativeBuilderAssetApp>());
        cfg_direct_missing.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
            dir.path().to_path_buf(),
            Vec::new(),
        )));
        let mut app_direct = nsh_testing::Headless::start(cfg_direct_missing).expect("start direct missing");
        app_direct
            .wait_for("direct_errs=1|asset:/tiles/0/0/0.png")
            .expect("native_map_view().on_tile_error must report missing asset tile");
    }

    #[test]
    fn http_snapshot_sends_whatwg_normalized_path_matching_exact_capability() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let recorded_paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let tile_color = [14u8, 190, 220, 255];
        let png = Arc::new(encode_solid_png(16, 16, tile_color));

        let stop_bg = Arc::clone(&stop);
        let paths_bg = Arc::clone(&recorded_paths);
        let png_bg = Arc::clone(&png);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            let target = req_line.split_whitespace().nth(1).unwrap_or("").to_owned();
                            paths_bg.lock().expect("lock paths").push(target.clone());
                            if target == "/tiles/0.png" {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    png_bg.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&png_bg);
                            } else {
                                let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            }
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        let (caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "network": {
                "http": [{
                    "host": "127.0.0.1",
                    "methods": ["GET"],
                    "pathPrefix": "/tiles/0.png"
                }]
            }
        }))
        .expect("valid exact-path capability");
        let sys = System::new(
            Arc::new(Access {
                declared: caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        );
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };

        // Template with dot-segment `/tiles/./0.png` must send normalized `GET /tiles/0.png`.
        let dot_tpl = format!("http://{addr}/tiles/./{{z}}.png");
        let rgba = Map::render_snapshot_rgba(cam, 256, 256, Some(dot_tpl), None, None, None, sys.clone())
            .expect("normalized /tiles/0.png must succeed");
        assert_eq!(&rgba[0..4], &tile_color);
        assert_eq!(
            *recorded_paths.lock().expect("lock paths"),
            vec!["/tiles/0.png".to_owned()],
            "wire HTTP request target must be WHATWG-normalized /tiles/0.png"
        );

        // Unauthorized path must be denied without touching the server.
        let bad_tpl = format!("http://{addr}/secret/{{z}}.png");
        let err = Map::render_snapshot_rgba(cam, 256, 256, Some(bad_tpl), None, None, None, sys)
            .expect_err("unauthorized path must fail");
        assert_eq!(err.code(), Some("ERR_ACCESS_DENIED"));
        assert_eq!(
            recorded_paths.lock().expect("lock paths").len(),
            1,
            "denied path must not send any HTTP request"
        );

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn asset_base_http_snapshot_enforces_refuse_connections_policy() {
        let tile_color = [180u8, 60, 210, 255];
        let server = LocalTileServer::start(tile_color);
        let base_url = format!("http://{}", server.addr);
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 0.0,
            bearing: None,
            pitch: None,
        };

        let refuse: RefuseConnections = Arc::new(|target: &str| {
            JsError::access_denied(format!("connections refused for {target}"), "network", target.to_owned())
        });
        let sys_refused =
            System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_asset_base(Some(nsh_core::image::AssetBase::Http(base_url.clone())))
                .with_refuse_connections(Some(refuse));

        let err = Map::render_snapshot_rgba(
            cam,
            256,
            256,
            Some("asset:/tiles/{z}/{x}/{y}.png".to_owned()),
            None,
            None,
            None,
            sys_refused,
        )
        .expect_err("AssetBase::Http must be blocked when refuse_connections is set");
        assert_eq!(err.code(), Some("ERR_ACCESS_DENIED"));
        assert_eq!(
            server.hits.load(Ordering::Relaxed),
            0,
            "refused AssetBase::Http snapshot must send zero HTTP requests"
        );

        let sys_allowed =
            System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_asset_base(Some(nsh_core::image::AssetBase::Http(base_url)));
        let rgba = Map::render_snapshot_rgba(
            cam,
            256,
            256,
            Some("asset:/tiles/{z}/{x}/{y}.png".to_owned()),
            None,
            None,
            None,
            sys_allowed,
        )
        .expect("AssetBase::Http without refuse_connections must succeed");
        assert_eq!(&rgba[0..4], &tile_color);
        assert_eq!(server.hits.load(Ordering::Relaxed), 1);
    }

    #[cfg(unix)]
    #[test]
    fn unix_fifo_in_directory_asset_base_returns_einval_without_blocking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tiles_dir = dir.path().join("tiles/0/0");
        std::fs::create_dir_all(&tiles_dir).expect("create tiles dir");
        let fifo_path = tiles_dir.join("0.png");
        let ok_path = tiles_dir.join("ok.png");
        let ok_color = [66u8, 210, 120, 255];
        std::fs::write(&ok_path, encode_solid_png(16, 16, ok_color)).expect("write ok png");

        let mkfifo_status = Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("run mkfifo");
        assert!(mkfifo_status.success(), "mkfifo must succeed");

        let root = dir.path().to_path_buf();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_asset_base(Some(nsh_core::image::AssetBase::Directory(root)));
            let cam = MapCamera {
                center: LngLat::new(0.0, 0.0),
                zoom: 0.0,
                bearing: None,
                pitch: None,
            };
            let fifo_res = Map::render_snapshot_rgba(
                cam,
                256,
                256,
                Some("asset:/tiles/{z}/{x}/{y}.png".to_owned()),
                None,
                None,
                None,
                sys.clone(),
            );
            let ok_res = Map::render_snapshot_rgba(
                cam,
                256,
                256,
                Some("asset:/tiles/0/0/ok.png".to_owned()),
                None,
                None,
                None,
                sys,
            );
            let _ = done_tx.send((fifo_res, ok_res));
        });

        let (fifo_res, ok_res) = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("FIFO directory asset snapshot must not block");
        let fifo_err = fifo_res.expect_err("FIFO directory asset must return EINVAL");
        assert_eq!(fifo_err.code(), Some("EINVAL"));

        let ok_rgba = ok_res.expect("regular PNG in same directory must render");
        assert_eq!(&ok_rgba[0..4], &ok_color);
    }

    #[cfg(unix)]
    static SYMLINK_ASSET_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);
    #[cfg(unix)]
    static SYMLINK_ASSET_MODE: Mutex<MapRenderMode> = Mutex::new(MapRenderMode::Raster);

    #[cfg(unix)]
    struct SymlinkAssetApp;

    #[cfg(unix)]
    impl Component for SymlinkAssetApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = SYMLINK_ASSET_TEMPLATE.lock().expect("lock tpl").clone();
            let mode = *SYMLINK_ASSET_MODE.lock().expect("lock mode");
            let errs = signal(0u32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("sym_errs={}", errs.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(tpl)
                        .mode(mode)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[cfg(unix)]
    #[test]
    fn component_directory_asset_context_blocks_escaping_symlink_and_allows_in_root_symlink() {
        let asset_root = tempfile::tempdir().expect("asset tempdir");
        let outside = tempfile::tempdir().expect("outside tempdir");
        let tiles_dir = asset_root.path().join("tiles");
        std::fs::create_dir_all(&tiles_dir).expect("create tiles dir");

        let ok_color = [20u8, 175, 95, 255];
        let secret_color = [255u8, 0, 255, 255];
        let normal_file = tiles_dir.join("normal.png");
        let in_root_link = tiles_dir.join("in_root.png");
        let secret_file = outside.path().join("secret.png");
        let escape_link = tiles_dir.join("escape.png");
        std::fs::write(&normal_file, encode_solid_png(16, 16, ok_color)).expect("write normal");
        std::fs::write(&secret_file, encode_solid_png(16, 16, secret_color)).expect("write secret");
        std::os::unix::fs::symlink(&normal_file, &in_root_link).expect("create in-root symlink");
        std::os::unix::fs::symlink(&secret_file, &escape_link).expect("create escaping symlink");

        // 1. In-root symlink loads cleanly in Raster mode without fs.read capability.
        *SYMLINK_ASSET_TEMPLATE.lock().expect("lock tpl") = Some("asset:/tiles/in_root.png".to_owned());
        *SYMLINK_ASSET_MODE.lock().expect("lock mode") = MapRenderMode::Raster;
        let mut cfg_ok = EngineConfig::new(nsh_testing::windowed_root::<SymlinkAssetApp>());
        cfg_ok.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
            asset_root.path().to_path_buf(),
            Vec::new(),
        )));
        cfg_ok.context = EngineContext::default()
            .with(nsh_core::image::AssetBase::Directory(asset_root.path().to_path_buf()));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app_ok = nsh_testing::Headless::start(cfg_ok).expect("start in-root symlink app");
        app_ok.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app_ok
                .wait(Duration::from_millis(30))
                .expect("pump in-root symlink");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(_, _, b)| b[0..4] == ok_color)
            {
                break;
            }
            assert!(Instant::now() < deadline, "in-root symlink asset must render");
        }
        app_ok
            .wait_for("sym_errs=0")
            .expect("in-root symlink has 0 errors");

        // 2. Escaping symlink is rejected in BOTH Raster and Native modes (no secret pixels, empty tileData).
        *SYMLINK_ASSET_TEMPLATE.lock().expect("lock tpl") = Some("asset:/tiles/escape.png".to_owned());
        for mode in [MapRenderMode::Raster, MapRenderMode::Native] {
            *SYMLINK_ASSET_MODE.lock().expect("lock mode") = mode;
            let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<SymlinkAssetApp>());
            cfg.assets = Some(Arc::new(nsh_testing::DirectoryAssets::new(
                asset_root.path().to_path_buf(),
                Vec::new(),
            )));
            cfg.context = EngineContext::default()
                .with(nsh_core::image::AssetBase::Directory(asset_root.path().to_path_buf()));
            let frame: CapturedFrame = Arc::new(Mutex::new(None));
            let tile_data: Arc<Mutex<serde_json::Value>> = Arc::new(Mutex::new(serde_json::Value::Null));
            let f_obs = Arc::clone(&frame);
            let td_obs = Arc::clone(&tile_data);
            let mut app = nsh_testing::Headless::start(cfg).expect("start escaping symlink app");
            app.observe(move |_, batch| {
                for item in &batch.items {
                    match item {
                        MountItem::Image {
                            source: Some(src), ..
                        } => {
                            if let Some(data) = &src.data
                                && let Some((w, h, bytes)) = data.rgba()
                            {
                                *f_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                            }
                        },
                        MountItem::ComponentProps { props, .. } => {
                            for (k, v) in props {
                                if k.as_ref() == "tileData"
                                    && let Some(val) = v
                                {
                                    *td_obs.lock().expect("lock td") = val.clone();
                                }
                            }
                        },
                        _ => {},
                    }
                }
            });
            app.wait_for("sym_errs=1")
                .expect("escaping symlink must emit TileError");
            if mode == MapRenderMode::Raster {
                if let Some((_, _, bytes)) = frame.lock().expect("lock rgba").as_ref() {
                    assert_ne!(
                        &bytes[0..4],
                        &secret_color,
                        "escaping symlink pixels must never appear in Raster frame"
                    );
                }
            } else {
                let td = tile_data.lock().expect("lock td");
                assert!(
                    td.as_object().is_none_or(|m| m.is_empty()),
                    "escaping symlink must never populate Native tileData: {td}"
                );
            }
        }
    }

    static TIMEOUT_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct StalledBodyTimeoutApp;

    impl Component for StalledBodyTimeoutApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = TIMEOUT_TILE_TEMPLATE.lock().expect("lock tpl").clone();
            let errs = signal(0u32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("timeout_errs={}", errs.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(3.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(1024))
                        .render_height(Some(768))
                        .flex_shrink_0()
                        .w(px(1024.0))
                        .h(px(768.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::TileError { .. }) {
                                errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn stalled_http_tile_bodies_timeout_release_slots_and_allow_queued_tiles_to_render() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stalled_count = Arc::new(AtomicUsize::new(0));
        let healthy_served = Arc::new(AtomicUsize::new(0));
        let healthy_color = [32u8, 220, 88, 255];
        let healthy_png = Arc::new(encode_solid_png(16, 16, healthy_color));

        let stop_bg = Arc::clone(&stop);
        let stalled_bg = Arc::clone(&stalled_count);
        let healthy_bg = Arc::clone(&healthy_served);
        let png_bg = Arc::clone(&healthy_png);
        let handle = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let stop = Arc::clone(&stop_bg);
                        let stalled = Arc::clone(&stalled_bg);
                        let healthy = Arc::clone(&healthy_bg);
                        let png = Arc::clone(&png_bg);
                        workers.push(std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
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
                            // Stall the first 8 requests after sending 200 chunked headers; serve all subsequent tiles.
                            let slot = stalled.fetch_add(1, Ordering::SeqCst);
                            if slot < 8 {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                                );
                                let _ = stream.flush();
                                while !stop.load(Ordering::Relaxed) {
                                    std::thread::sleep(Duration::from_millis(10));
                                }
                                return;
                            }
                            healthy.fetch_add(1, Ordering::SeqCst);
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                png.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&png);
                        }
                    }));
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        *TIMEOUT_TILE_TEMPLATE.lock().expect("lock tpl") =
            Some(format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png"));
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<StalledBodyTimeoutApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(1100.0), Points(840.0));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start stalled timeout app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        // Wait for all 8 semaphore slots to become stalled on open response bodies.
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(20)).expect("wait for 8 stalled");
            if stalled_count.load(Ordering::SeqCst) >= 8 {
                break;
            }
            assert!(Instant::now() < deadline, "all 8 semaphore slots should open");
        }
        assert_eq!(
            healthy_served.load(Ordering::SeqCst),
            0,
            "queued healthy tiles must be waiting while all 8 permits are held"
        );

        // Advance virtual clock past the 15 s tile fetch timeout while keeping camera completely still!
        app.wait(Duration::from_secs(16))
            .expect("advance virtual clock past 15 s timeout");
        app.wait_for("timeout_errs=8")
            .expect("all 8 stalled tiles must time out and emit TileError");

        // Released permits must allow the remaining queued visible tiles (row 2) to load and render green!
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            app.wait(Duration::from_millis(30))
                .expect("pump queued healthy tiles");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 1024
                && *h == 768
                && bytes.as_chunks::<4>().0.contains(&healthy_color)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "queued healthy tiles must render after stalled fetches time out and release permits"
            );
        }
        assert!(healthy_served.load(Ordering::SeqCst) >= 4);

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    struct StaleNativeFenceApp;

    impl Component for StaleNativeFenceApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let regions = signal(0u32);
            let cam_summary = signal(String::from("0.0,0.0,2.0"));
            let direct_regions = signal(0u32);
            let direct_zoom = signal(2.0_f64);
            let direct_cam = signal(MapCamera {
                center: LngLat::new(0.0, 0.0),
                zoom: 2.0,
                bearing: None,
                pitch: None,
            });

            view()
                .size_full()
                .flex_col()
                .child(text(move || {
                    format!(
                        "mv={}|{}|direct={}|{:.1}",
                        regions.get(),
                        cam_summary.get(),
                        direct_regions.get(),
                        direct_zoom.get()
                    )
                }))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(45.0, 0.0),
                                    zoom: 5.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                            direct_cam.set(MapCamera {
                                center: LngLat::new(45.0, 0.0),
                                zoom: 5.0,
                                bearing: None,
                                pitch: None,
                            });
                        })
                        .child(text("ExternalJump")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .mode(MapRenderMode::Native)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(128.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if let MapViewEvent::RegionChange { camera } = ev {
                                regions.update(|c| *c = c.saturating_add(1));
                                cam_summary.set(format!(
                                    "{:.1},{:.1},{:.1}",
                                    camera.center.lng, camera.center.lat, camera.zoom
                                ));
                            }
                        }),
                )
                .child(
                    native_map_view()
                        .camera(direct_cam)
                        .on_region_change(move |cam| {
                            direct_regions.update(|c| *c = c.saturating_add(1));
                            direct_zoom.set(cam.zoom);
                        })
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(128.0)),
                )
        }
    }

    #[test]
    fn stale_native_region_change_with_old_ext_seq_is_rejected_after_fly_to() {
        let cfg = EngineConfig::new(nsh_testing::windowed_root::<StaleNativeFenceApp>());
        let native_ids: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let ids_obs = Arc::clone(&native_ids);
        let mut app = nsh_testing::Headless::start(cfg).expect("start stale fence app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Component { id, name } = item
                    && name.as_ref() == "nsh-map.mapview"
                {
                    ids_obs.lock().expect("lock ids").push(*id);
                }
            }
        });

        app.wait_for("mv=0|0.0,0.0,2.0|direct=0|2.0")
            .expect("initial state");
        let ids = native_ids.lock().expect("lock ids").clone();
        assert_eq!(ids.len(), 2, "expected both MapView(Native) and native_map_view()");
        let mv_id = ids[0];
        let direct_id = ids[1];

        // External fly_to / prop update advances extSeq to 1 on both components.
        app.press("ExternalJump").expect("trigger external jump");
        app.wait_for("mv=1|45.0,0.0,5.0|direct=0|2.0")
            .expect("MapView fly_to applied");

        // Delayed old native gesture event from extSeq=0 arrives AFTER fly_to -> MUST BE REJECTED by BOTH!
        for id in [mv_id, direct_id] {
            app.native_event(
                &format!("view:{id}"),
                "regionChange",
                serde_json::json!({
                    "center": { "lng": -30.0, "lat": 0.0 },
                    "zoom": 3.0,
                    "bearing": null,
                    "pitch": null,
                    "_nshSeq": 1,
                    "_nshExtSeq": 0
                }),
            )
            .expect("dispatch stale extSeq=0 event");
        }
        app.wait(Duration::from_millis(60)).expect("settle stale events");
        app.wait_for("mv=1|45.0,0.0,5.0|direct=0|2.0")
            .expect("stale extSeq=0 native events must not overwrite newer fly_to or emit RegionChange");

        // New gesture event on current extSeq=1 -> MUST BE ACCEPTED by BOTH!
        for id in [mv_id, direct_id] {
            app.native_event(
                &format!("view:{id}"),
                "regionChange",
                serde_json::json!({
                    "center": { "lng": 50.0, "lat": 0.0 },
                    "zoom": 6.0,
                    "bearing": null,
                    "pitch": null,
                    "_nshSeq": 2,
                    "_nshExtSeq": 1
                }),
            )
            .expect("dispatch current extSeq=1 event");
        }
        app.wait_for("mv=2|50.0,0.0,6.0|direct=1|6.0")
            .expect("current extSeq=1 gesture must be accepted by both MapView and native_map_view()");
    }

    struct ControlledCameraMergeApp;

    impl Component for ControlledCameraMergeApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let controlled_center = signal(LngLat::new(0.0, 0.0));
            let controlled_zoom = signal(2.0_f64);
            let readout = signal(String::from("init"));

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("cam={}", readout.get())))
                .child(
                    view()
                        .flex_row()
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || {
                                    if let Some(api) = map_ref.api::<MapViewApi>() {
                                        api.fly_to(MapCamera {
                                            center: LngLat::new(30.0, 15.0),
                                            zoom: 2.0,
                                            bearing: None,
                                            pitch: None,
                                        });
                                    }
                                })
                                .child(text("PanAway")),
                        )
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || controlled_zoom.set(5.0))
                                .child(text("SetZoomOnly")),
                        )
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || controlled_center.set(LngLat::new(-40.0, 10.0)))
                                .child(text("SetCenterOnly")),
                        )
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || {
                                    if let Some(api) = map_ref.api::<MapViewApi>() {
                                        let center = api.screen_to_lng_lat(128.0, 128.0);
                                        // Measure zoom via horizontal degree span across 256px (360 / 2^zoom).
                                        let right = api.screen_to_lng_lat(256.0, 128.0);
                                        let half_span = (right.lng - center.lng).rem_euclid(360.0);
                                        let est_zoom = (180.0 / half_span).log2();
                                        readout.set(format!(
                                            "{:.1},{:.1},{:.1}",
                                            center.lng, center.lat, est_zoom
                                        ));
                                    }
                                })
                                .child(text("ReadCam")),
                        ),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(controlled_center)
                        .zoom(controlled_zoom)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0)),
                )
        }
    }

    #[test]
    fn controlled_zoom_update_preserves_panned_center_and_controlled_center_preserves_zoom() {
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<ControlledCameraMergeApp>());
        cfg.environment.os = nsh_core::platform::Os::Linux;
        cfg.viewport = nsh_core::geometry::Size::new(Points(480.0), Points(360.0));
        let mut app = nsh_testing::Headless::start(cfg).expect("start controlled camera merge app");
        app.wait_for("cam=init").expect("initial render");

        // 1. Move camera center away from controlled prop (0, 0) -> (30, 15).
        app.press("PanAway").expect("move center to (30, 15)");
        // 2. Update ONLY controlled zoom (2 -> 5): center MUST remain (30, 15)!
        app.press("SetZoomOnly").expect("update zoom prop only");
        app.press("ReadCam").expect("read camera after SetZoomOnly");
        app.wait_for("cam=30.0,15.0,5.0")
            .expect("updating controlled zoom alone must preserve panned center (30, 15)");

        // 3. Wheel zoom from 5 -> 6 via map interaction.
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(-120.0)))
            .expect("wheel zoom to 6");
        // 4. Update ONLY controlled center ((0, 0) -> (-40, 10)): zoom MUST remain 6.0!
        app.press("SetCenterOnly").expect("update center prop only");
        app.press("ReadCam").expect("read camera after SetCenterOnly");
        app.wait_for("cam=-40.0,10.0,6.0")
            .expect("updating controlled center alone must preserve gestured zoom 6.0");
    }

    static BUDGET_TILE_TEMPLATE: Mutex<Option<String>> = Mutex::new(None);

    struct StrokeBudgetIsolationApp;

    impl Component for StrokeBudgetIsolationApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = BUDGET_TILE_TEMPLATE.lock().expect("lock tpl").clone();
            let polylines = signal(Vec::<MapPolyline>::new());
            let errs = signal(0u32);
            let last_err_id = signal(String::new());

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("budget_errs={}|{}", errs.get(), last_err_id.get())))
                .child(
                    view()
                        .flex_row()
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || {
                                    let mut pts = Vec::with_capacity(24_001);
                                    for i in 0..24_001usize {
                                        let lng = if i % 2 == 0 { -10.0 } else { 10.0 };
                                        pts.push(LngLat::new(lng, 0.0));
                                    }
                                    polylines.set(vec![MapPolyline {
                                        id: "huge-budget".to_owned(),
                                        points: pts,
                                        color: Some("#ff0000".to_owned()),
                                        width: Some(4.0),
                                    }]);
                                })
                                .child(text("SetOversizedLine")),
                        )
                        .child(
                            view()
                                .px_2()
                                .py_1()
                                .on_press(move || {
                                    polylines.set(vec![MapPolyline {
                                        id: "short-ok".to_owned(),
                                        points: vec![LngLat::new(-30.0, 0.0), LngLat::new(30.0, 0.0)],
                                        color: Some("#ff0000".to_owned()),
                                        width: Some(6.0),
                                    }]);
                                })
                                .child(text("SetShortLine")),
                        ),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(0.0)
                        .tile_url_template(tpl)
                        .polylines(polylines)
                        .markers(vec![MapMarker {
                            id: "keep-lime".to_owned(),
                            position: LngLat::new(0.0, 40.0),
                            title: None,
                            color: Some("#00ff00".to_owned()),
                        }])
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(4096))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(4096.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, .. } = ev {
                                errs.update(|c| *c = c.saturating_add(1));
                                last_err_id.set(url.clone());
                            }
                        }),
                )
        }
    }

    #[test]
    fn oversized_stroke_budget_polyline_isolated_in_raster_map_view_without_blanking_tiles() {
        // 1. Verify synchronous snapshot API still returns EINVAL for the 24,001-point polyline on 4096x256 zoom 0.
        let mut huge_pts = Vec::with_capacity(24_001);
        for i in 0..24_001usize {
            huge_pts.push(LngLat::new(if i % 2 == 0 { -10.0 } else { 10.0 }, 0.0));
        }
        let sys = System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default());
        let snap_err = Map::render_snapshot_rgba(
            MapCamera {
                center: LngLat::new(0.0, 0.0),
                zoom: 0.0,
                bearing: None,
                pitch: None,
            },
            4096,
            256,
            None,
            None,
            Some(vec![MapPolyline {
                id: "huge-budget".to_owned(),
                points: huge_pts,
                color: Some("#ff0000".to_owned()),
                width: Some(4.0),
            }]),
            None,
            sys,
        )
        .expect_err("snapshot API must return EINVAL when stroke segment budget is exceeded");
        assert_eq!(snap_err.code(), Some("EINVAL"));

        // 2. Verify Raster MapView isolates the budget error, emits TileError, and preserves 4096x256 tiles + lime marker.
        let tile_color = [25u8, 65, 130, 255];
        let server = LocalTileServer::start(tile_color);
        *BUDGET_TILE_TEMPLATE.lock().expect("lock tpl") = Some(server.url_template());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<StrokeBudgetIsolationApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(4120.0), Points(340.0));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start stroke budget app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        app.wait_for("budget_errs=0|").expect("initial render");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump tile");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(w, h, b)| *w == 4096 && *h == 256 && b[0..4] == tile_color)
            {
                break;
            }
            assert!(Instant::now() < deadline, "4096x256 tile must load");
        }

        // Add oversized 24,001-point polyline -> emits TileError("polyline:huge-budget"), keeps 4096x256 tiles & lime marker!
        app.press("SetOversizedLine").expect("set oversized line");
        app.wait_for("budget_errs=1|polyline:huge-budget")
            .expect("oversized polyline must emit TileError with polyline ID");
        {
            let guard = latest_rgba.lock().expect("lock rgba");
            let (w, h, bytes) = guard.as_ref().expect("rendered frame");
            assert_eq!((*w, *h), (4096, 256), "frame must not collapse to 1x1");
            assert_eq!(&bytes[0..4], &tile_color, "loaded tile pixels must remain");
            let marker_screen = lng_lat_to_screen(
                LngLat::new(0.0, 40.0),
                LngLat::new(0.0, 0.0),
                0.0,
                ViewportSize::new(4096, 256).unwrap(),
            )
            .unwrap();
            let mx = marker_screen.x.round() as usize + 4;
            let my = marker_screen.y.round() as usize;
            let idx = (my * 4096 + mx) * 4;
            assert_eq!(
                &bytes[idx..idx + 4],
                &[0, 255, 0, 255],
                "independent lime marker must remain rendered"
            );
        }

        // Replace with short valid red polyline -> renders cleanly at center (2048, 128)!
        app.press("SetShortLine").expect("set short line");
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump short line");
            let guard = latest_rgba.lock().expect("lock rgba");
            if let Some((w, h, bytes)) = guard.as_ref()
                && *w == 4096
                && *h == 256
                && bytes[(128 * 4096 + 2048) * 4..(128 * 4096 + 2048) * 4 + 4] == [255, 0, 0, 255]
            {
                break;
            }
            assert!(Instant::now() < deadline, "short replacement polyline must render red");
        }
    }

    #[test]
    fn geojson_fill_null_falls_back_to_marker_color_in_raster() {
        let vp = ViewportSize::new(128, 128).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let center_idx = (64 * 128 + 64) * 4;

        let doc_null_fill = GeoJsonDocument::parse(
        r##"{"type":"Feature","properties":{"fill":null,"marker-color":"#ff0000","stroke":"transparent"},"geometry":{"type":"Point","coordinates":[0,0]}}"##,
    )
    .expect("parse fill:null with marker-color");
        let rgba_red =
            composite_map_rgba(vp, cam, &[], Some(&doc_null_fill), &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
                .unwrap();
        assert_eq!(
            &rgba_red[center_idx..center_idx + 4],
            &[255, 0, 0, 255],
            "fill: null must fall back to opaque marker-color #ff0000"
        );

        let doc_green_fill = GeoJsonDocument::parse(
        r##"{"type":"Feature","properties":{"fill":"#00ff00","marker-color":"#ff0000","stroke":"transparent"},"geometry":{"type":"Point","coordinates":[0,0]}}"##,
    )
    .expect("parse explicit string fill with marker-color");
        let rgba_green =
            composite_map_rgba(vp, cam, &[], Some(&doc_green_fill), &[], &[], [0, 0, 0, 255], [0, 0, 0, 0])
                .unwrap();
        assert_eq!(
            &rgba_green[center_idx..center_idx + 4],
            &[0, 255, 0, 255],
            "explicit string fill must take precedence over marker-color"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hardened_file_and_asset_reads_handle_in_root_symlink_and_reject_fifo_and_leaf_symlink() {
        use std::os::unix::fs::symlink;

        let root_dir = tempfile::tempdir().expect("tempdir root");
        let outside_dir = tempfile::tempdir().expect("tempdir outside");
        let tiles_dir = root_dir.path().join("tiles");
        std::fs::create_dir_all(&tiles_dir).expect("create tiles dir");

        let real_color = [18u8, 170, 92, 255];
        let real_png = encode_solid_png(8, 8, real_color);
        let real_path = tiles_dir.join("real.png");
        std::fs::write(&real_path, &real_png).expect("write real.png");

        // 1. Legal in-root symlink inside AssetBase::Directory succeeds.
        let in_root_link = tiles_dir.join("alias.png");
        symlink(&real_path, &in_root_link).expect("create in-root symlink");

        // 2. Escaping symlink pointing outside AssetBase::Directory is denied.
        let outside_secret = outside_dir.path().join("secret.png");
        std::fs::write(&outside_secret, &real_png).expect("write outside png");
        let escaping_link = tiles_dir.join("escape.png");
        symlink(&outside_secret, &escaping_link).expect("create escaping symlink");

        // 3. FIFO inside root must return EINVAL immediately without blocking.
        let fifo_path = tiles_dir.join("pipe.png");
        let mkfifo_status = Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("run mkfifo");
        assert!(mkfifo_status.success(), "mkfifo must succeed");

        let root_str = root_dir.path().to_string_lossy().to_string();
        let (caps, _) = Capabilities::from_json_lenient(&serde_json::json!({
            "fs": { "read": [root_str] }
        }))
        .expect("valid caps");
        let sys = System::new(
            Arc::new(Access {
                declared: caps,
                granted: None,
            }),
            None,
            TrustedPaths::default(),
            Quotas::default(),
        )
        .with_asset_base(Some(nsh_core::image::AssetBase::Directory(root_dir.path().to_path_buf())));

        let (tile, _) = fetch_tile_bytes_and_decode("asset:/tiles/alias.png", &sys, 2_000)
            .expect("in-root symlink inside AssetBase::Directory must succeed");
        assert_eq!(&tile.rgba[0..4], &real_color);

        // Regular file:// PNG read succeeds and libc O_NONBLOCK | O_NOFOLLOW rejects leaf symlink with ELOOP.
        let real_file_url = url::Url::from_file_path(&real_path).unwrap().to_string();
        let (file_tile, _) =
            fetch_tile_bytes_and_decode(&real_file_url, &sys, 2_000).expect("regular file:// PNG must load");
        assert_eq!(&file_tile.rgba[0..4], &real_color);
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            let open_err = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
                .open(&in_root_link)
                .expect_err("O_NOFOLLOW must reject leaf symlink directly");
            assert_eq!(
                open_err.raw_os_error(),
                Some(libc::ELOOP),
                "expected libc::ELOOP for leaf symlink open, got {open_err:?}"
            );
        }

        let esc_err = fetch_tile_bytes_and_decode("asset:/tiles/escape.png", &sys, 2_000)
            .expect_err("escaping symlink must be rejected");
        assert!(
            matches!(esc_err, MapError::AccessDenied { .. }),
            "expected AccessDenied for escaping symlink, got {esc_err:?}"
        );

        let fifo_asset_err = fetch_tile_bytes_and_decode("asset:/tiles/pipe.png", &sys, 2_000)
            .expect_err("FIFO asset must be rejected without blocking");
        assert!(
            matches!(fifo_asset_err, MapError::InvalidInput(_)),
            "expected InvalidInput for FIFO asset, got {fifo_asset_err:?}"
        );

        let fifo_file_url = url::Url::from_file_path(&fifo_path).unwrap().to_string();
        let fifo_file_err = fetch_tile_bytes_and_decode(&fifo_file_url, &sys, 2_000)
            .expect_err("FIFO file:// URL must be rejected without blocking");
        assert!(
            matches!(fifo_file_err, MapError::InvalidInput(_)),
            "expected InvalidInput for FIFO file://, got {fifo_file_err:?}"
        );

        // 4. Direct disk cache entry replaced by a leaf symlink is rejected via O_NOFOLLOW.
        let cache_dir = tempfile::tempdir().expect("cache tempdir");
        let mut cache = nsh_map::TileCache::new(8, Some(cache_dir.path().to_path_buf()));
        let cached_url = "https://example.invalid/tiles/0/0/0.png";
        cache.insert(
            cached_url.to_owned(),
            DecodedTile {
                width: 8,
                height: 8,
                rgba: Arc::from(vec![0u8; 8 * 8 * 4]),
            },
            Some(&real_png),
        );
        let mut disk_entries: Vec<_> = std::fs::read_dir(cache_dir.path())
            .expect("read cache dir")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        assert_eq!(disk_entries.len(), 1);
        let disk_file = disk_entries.pop().unwrap();
        std::fs::remove_file(&disk_file).expect("remove cached file");
        symlink(&outside_secret, &disk_file).expect("swap disk cache entry with leaf symlink");
        cache.clear();
        assert!(
            cache.get(cached_url).is_none(),
            "leaf symlink swapped into disk cache must be rejected by O_NOFOLLOW"
        );
    }

    static HTTP_ASSET_TPL: Mutex<Option<String>> = Mutex::new(None);

    struct HttpAssetBaseApp;

    impl Component for HttpAssetBaseApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = signal(HTTP_ASSET_TPL.lock().expect("lock tpl").clone());
            let zoom = signal(0.0f64);
            let blocked = signal(false);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("http_asset_blocked={}", blocked.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || zoom.set(1.0))
                        .child(text("ZoomToRedirect")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(zoom)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { url, message } = ev
                                && url.starts_with("asset:/tiles/1/")
                                && message.contains("not granted")
                            {
                                blocked.set(true);
                            }
                        }),
                )
        }
    }

    #[test]
    fn component_http_asset_base_enforces_network_access_and_blocks_cross_origin_redirect() {
        // Unauthorized server 2 (must receive 0 requests).
        let srv2 = LocalTileServer::start([250, 10, 10, 255]);
        let srv2_addr = srv2.addr;

        // Authorized server 1:
        // - /tiles/0/0/0.png -> 302 /actual/ok.png (same authorized origin) -> 200 green PNG
        // - /tiles/1/* -> 302 http://{srv2_addr}/tiles/stolen.png (unauthorized origin)
        let ok_color = [32u8, 196, 88, 255];
        let ok_png = Arc::new(encode_solid_png(16, 16, ok_color));
        let listener1 = TcpListener::bind("127.0.0.1:0").expect("bind srv1");
        listener1.set_nonblocking(true).expect("set_nonblocking");
        let srv1_addr = listener1.local_addr().expect("srv1 local_addr");
        let stop1 = Arc::new(AtomicBool::new(false));
        let stop1_bg = Arc::clone(&stop1);
        let ok_png_bg = Arc::clone(&ok_png);
        let handle1 = std::thread::spawn(move || {
            while !stop1_bg.load(Ordering::Relaxed) {
                match listener1.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            if path == "/tiles/0/0/0.png" {
                                let resp = "HTTP/1.1 302 Found\r\nLocation: /actual/ok.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(resp.as_bytes());
                            } else if path == "/actual/ok.png" {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    ok_png_bg.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&ok_png_bg);
                            } else if path.starts_with("/tiles/1/") {
                                let resp = format!(
                                    "HTTP/1.1 302 Found\r\nLocation: http://{srv2_addr}/tiles/stolen.png\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            } else {
                                let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            }
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        *HTTP_ASSET_TPL.lock().expect("lock tpl") = Some("asset:/tiles/{z}/{x}/{y}.png".to_owned());

        let (caps, dropped) = Capabilities::from_json_lenient(&serde_json::json!({
            "network": {
                "http": [{
                    "host": "127.0.0.1",
                    "port": srv1_addr.port(),
                    "methods": ["GET"]
                }]
            }
        }))
        .expect("valid http caps");
        assert!(dropped.is_empty(), "http rule must parse cleanly: {dropped:?}");

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<HttpAssetBaseApp>().capabilities(caps));
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.context =
            EngineContext::default().with(nsh_core::image::AssetBase::Http(format!("http://{srv1_addr}")));
        cfg.viewport = nsh_core::geometry::Size::new(Points(320.0), Points(340.0));

        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start http asset app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        // Zoom 0 tile redirects within authorized srv1 and renders green pixels.
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump z0 tile");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(w, h, b)| {
                    *w == 256 && *h == 256 && b[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4] == ok_color
                })
            {
                break;
            }
            assert!(Instant::now() < deadline, "same-origin redirected asset:/ tile must render");
        }

        // Zoom 1 redirects to unauthorized srv2 -> must emit TileError and never hit srv2!
        app.press("ZoomToRedirect").expect("switch to zoom 1");
        app.wait_for("http_asset_blocked=true")
            .expect("cross-origin redirect to unauthorized server must emit TileError");
        assert_eq!(
            srv2.hits.load(Ordering::Relaxed),
            0,
            "unauthorized redirect target server must receive zero requests"
        );

        stop1.store(true, Ordering::Relaxed);
        let _ = handle1.join();
    }

    static LARGE_TILE_BUDGET_TPL: Mutex<Option<String>> = Mutex::new(None);
    static LARGE_TILE_BUDGET_ERRS: AtomicUsize = AtomicUsize::new(0);

    struct LargeTileBudgetApp;

    impl Component for LargeTileBudgetApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = signal(LARGE_TILE_BUDGET_TPL.lock().expect("lock tpl").clone());
            let budget_errs = signal(0u32);
            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("tile_budget_errs={}", budget_errs.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(5.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Raster)
                        .render_width(Some(2560))
                        .render_height(Some(1536))
                        .flex_shrink_0()
                        .w(px(2560.0))
                        .h(px(1536.0))
                        .on_tile_error(move |ev: &MapViewEvent| {
                            if let MapViewEvent::TileError { message, .. } = ev
                                && message.contains("byte budget")
                            {
                                LARGE_TILE_BUDGET_ERRS.fetch_add(1, Ordering::Relaxed);
                                budget_errs.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn tile_cache_hard_byte_budget_bounds_memory_and_emits_tile_error_on_overflow() {
        // 1. Direct TileCache budget check with pinned entries and data URL accounting.
        let tile_4k = DecodedTile {
            width: 32,
            height: 32,
            rgba: Arc::from(vec![99u8; 32 * 32 * 4]), // 4096 bytes
        };
        let mut cache = nsh_map::TileCache::new(64, None).with_max_bytes(9_000);
        let mut pinned = HashSet::new();
        pinned.insert("https://t/1.png".to_owned());
        pinned.insert("https://t/2.png".to_owned());
        pinned.insert("https://t/3.png".to_owned());
        cache.set_pinned(pinned);

        cache
            .try_insert("https://t/1.png".to_owned(), tile_4k.clone(), None)
            .expect("1st pinned tile fits (4096 <= 9000)");
        cache
            .try_insert("https://t/2.png".to_owned(), tile_4k.clone(), None)
            .expect("2nd pinned tile fits (8192 <= 9000)");
        let err = cache
            .try_insert("https://t/3.png".to_owned(), tile_4k.clone(), None)
            .expect_err("3rd pinned tile exceeds 9000 byte budget");
        assert!(
            matches!(&err, MapError::TileFetch { message, .. } if message.contains("byte budget")),
            "expected byte budget error, got {err:?}"
        );
        assert!(cache.total_bytes() <= 9_000);
        assert!(cache.get("https://t/1.png").is_some(), "existing tiles must remain");
        assert!(cache.get("https://t/2.png").is_some(), "existing tiles must remain");

        // 2. End-to-end MapView with 1024x1024 PNG tiles (4 MiB RGBA each) on 2560x1536 zoom-5 viewport
        // (10x6 = 60 distinct visible tiles = 240 MiB > 128 MiB DEFAULT_TILE_CACHE_MAX_BYTES):
        // must emit TileError for overflow tiles without OOM and preserve rendered tiles!
        let tile_color = [66u8, 132, 198, 255];
        let big_png = Arc::new(encode_solid_png(1024, 1024, tile_color));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind big tile server");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let png_bg = Arc::clone(&big_png);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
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
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                png_bg.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&png_bg);
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        LARGE_TILE_BUDGET_ERRS.store(0, Ordering::Relaxed);
        *LARGE_TILE_BUDGET_TPL.lock().expect("lock tpl") =
            Some(format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png"));
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<LargeTileBudgetApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(2600.0), Points(1620.0));
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start large tile budget app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.wait(Duration::from_millis(50)).expect("pump large tiles");
            let has_budget_err = LARGE_TILE_BUDGET_ERRS.load(Ordering::Relaxed) > 0;
            let has_rendered_tile =
                latest_rgba
                    .lock()
                    .expect("lock rgba")
                    .as_ref()
                    .is_some_and(|(w, h, b)| {
                        *w == 2560 && *h == 1536 && b.as_chunks::<4>().0.contains(&tile_color)
                    });
            if has_budget_err && has_rendered_tile {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "expected tile cache byte budget error while preserving rendered tiles"
            );
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn antimeridian_polyline_stays_on_edge_while_full_world_polygon_fills_center_rust_and_js() {
        let vp = ViewportSize::new(512, 256).unwrap();
        let cam = MapCamera {
            center: LngLat::new(0.0, 0.0),
            zoom: 1.0,
            bearing: None,
            pitch: None,
        };
        let bg = [0u8, 0, 0, 255];

        // 1. Rust MapPolyline (-180, -10) -> (180, 10) must stay on antimeridian edge (x=0), never crossing center (256,128).
        let line = MapPolyline {
            id: "am-edge".to_owned(),
            points: vec![LngLat::new(-180.0, -10.0), LngLat::new(180.0, 10.0)],
            color: Some("#ff0000".to_owned()),
            width: Some(6.0),
        };
        let rgba_line = composite_map_rgba(vp, cam, &[], None, &[line], &[], bg, [0, 0, 0, 0]).unwrap();
        let center_idx = (128 * 512 + 256) * 4;
        let edge_idx = (128 * 512) * 4;
        assert_eq!(
            &rgba_line[center_idx..center_idx + 4],
            &bg,
            "antimeridian MapPolyline must not cross prime meridian center"
        );
        assert_eq!(
            &rgba_line[edge_idx..edge_idx + 4],
            &[255, 0, 0, 255],
            "antimeridian MapPolyline must draw along antimeridian edge x=0"
        );

        // 2. Rust GeoJSON LineString [[-180,-10],[180,10]] behaves identically.
        let gj_line = GeoJsonDocument::parse(
        r##"{"type":"Feature","properties":{"stroke":"#ff0000","stroke-width":6},"geometry":{"type":"LineString","coordinates":[[-180,-10],[180,10]]}}"##,
    )
    .unwrap();
        let rgba_gj_line =
            composite_map_rgba(vp, cam, &[], Some(&gj_line), &[], &[], bg, [0, 0, 0, 0]).unwrap();
        assert_eq!(
            &rgba_gj_line[center_idx..center_idx + 4],
            &bg,
            "antimeridian GeoJSON LineString must not cross prime meridian center"
        );
        assert_eq!(
            &rgba_gj_line[edge_idx..edge_idx + 4],
            &[255, 0, 0, 255],
            "antimeridian GeoJSON LineString must draw along antimeridian edge"
        );

        // 3. Full-360 Polygon rectangle still spans the full world and fills center (256, 128).
        let gj_poly = GeoJsonDocument::parse(
        r##"{"type":"Feature","properties":{"fill":"#00ff00","fill-opacity":1,"stroke":"transparent"},"geometry":{"type":"Polygon","coordinates":[[[-180,-40],[180,-40],[180,40],[-180,40],[-180,-40]]]}}"##,
    )
    .unwrap();
        let rgba_poly = composite_map_rgba(vp, cam, &[], Some(&gj_poly), &[], &[], bg, [0, 0, 0, 0]).unwrap();
        assert_eq!(
            &rgba_poly[center_idx..center_idx + 4],
            &[0, 255, 0, 255],
            "full-360 polygon ring must still fill center"
        );

        // 4. Native JS bridge parity in Node VM.
        let html = build_native_map_html();
        let script_start = html.find("<script>").expect("script start") + "<script>".len();
        let script_end = html.rfind("</script>").expect("script end");
        let bridge_js = &html[script_start..script_end];

        let harness = r#"
const vm = require('vm');
const bridgeJs = process.env.BRIDGE_JS;
const strokedSegments = [];
let curPath = [];
const ctx = {
  setTransform() {}, fillRect() {}, strokeRect() {}, drawImage() {},
  save() {}, restore() {}, arc() {}, fill() {},
  beginPath() { curPath = []; },
  moveTo(x, y) { curPath.push({ op: 'M', x, y }); },
  lineTo(x, y) { curPath.push({ op: 'L', x, y }); },
  closePath() { curPath.push({ op: 'Z' }); },
  stroke() {
    for (let i = 1; i < curPath.length; i++) {
      if (curPath[i - 1].x !== undefined && curPath[i].x !== undefined) {
        strokedSegments.push([curPath[i - 1].x, curPath[i].x]);
      }
    }
  },
  fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1,
};
const canvas = {
  clientWidth: 512, clientHeight: 256, width: 512, height: 256,
  getContext() { return ctx; },
  addEventListener() {},
  getBoundingClientRect() { return { left: 0, top: 0, width: 512, height: 256 }; },
};
const sandbox = {
  window: { devicePixelRatio: 1, addEventListener() {}, ipc: { postMessage() {} } },
  document: { getElementById() { return canvas; } },
  Image: class {},
  Math, Number, String, Array, Object, Set, Map, JSON, Date, isFinite,
};
sandbox.window.window = sandbox.window;
vm.runInNewContext(bridgeJs, sandbox);
const api = sandbox.window.__nshMap;
api.setProp('camera', { center: { lng: 0, lat: 0 }, zoom: 1 });
api.setProp('polylines', [{ id: 'am', points: [{ lng: -180, lat: -10 }, { lng: 180, lat: 10 }], color: '#ff0000', width: 4 }]);
const crossedCenter = strokedSegments.some(([x0, x1]) => (x0 < 256 && x1 > 256) || (x1 < 256 && x0 > 256));
if (crossedCenter) throw new Error('JS polyline crossed center: ' + JSON.stringify(strokedSegments));
const touchedEdge = strokedSegments.some(([x0, x1]) => Math.abs(x0) < 1e-6 && Math.abs(x1) < 1e-6);
if (!touchedEdge) throw new Error('JS polyline did not draw along antimeridian edge: ' + JSON.stringify(strokedSegments));

// Now verify full-360 polygon still spans width 512 across center x=256.
strokedSegments.length = 0;
api.setProp('polylines', []);
api.setProp('geojson', JSON.stringify({
  type: 'Feature',
  properties: { fill: '#00ff00', 'fill-opacity': 1, stroke: '#0000ff', 'stroke-width': 2 },
  geometry: { type: 'Polygon', coordinates: [[[-180, -40], [180, -40], [180, 40], [-180, 40], [-180, -40]]] },
}));
const polyCrossedCenter = strokedSegments.some(([x0, x1]) => (x0 < 256 && x1 > 256) || (x1 < 256 && x0 > 256));
if (!polyCrossedCenter) throw new Error('JS full-360 polygon failed to span center: ' + JSON.stringify(strokedSegments));
console.log('OK');
"#;
        let out = Command::new("node")
            .arg("-e")
            .arg(harness)
            .env("BRIDGE_JS", bridge_js)
            .output()
            .expect("run node harness");
        assert!(
            out.status.success(),
            "node antimeridian parity harness failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    static NATIVE_PREVIEW_TPL: Mutex<Option<String>> = Mutex::new(None);

    struct NativePreviewCameraApp;

    impl Component for NativePreviewCameraApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let map_ref = component_ref::<MapView>();
            let tpl = signal(NATIVE_PREVIEW_TPL.lock().expect("lock tpl").clone());
            let region_count = signal(0u32);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("native_region_changes={}", region_count.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || {
                            if let Some(api) = map_ref.api::<MapViewApi>() {
                                api.fly_to(MapCamera {
                                    center: LngLat::new(0.0, 0.0),
                                    zoom: 4.0,
                                    bearing: None,
                                    pitch: None,
                                });
                            }
                        })
                        .child(text("FlyCenter")),
                )
                .child(
                    map_view()
                        .component_ref(&map_ref)
                        .center(LngLat::new(-90.0, 0.0))
                        .zoom(4.0)
                        .tile_url_template(tpl)
                        .mode(MapRenderMode::Native)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if matches!(ev, MapViewEvent::RegionChange { .. }) {
                                region_count.update(|c| *c = c.saturating_add(1));
                            }
                        }),
                )
        }
    }

    #[test]
    fn native_drag_emits_throttled_preview_camera_for_host_tiles_without_premature_region_change() {
        // Part A: Verify JS bridge throttles previewCamera during pointermove, clears on cancel, and emits 1 regionChange on pointerup.
        let html = build_native_map_html();
        let script_start = html.find("<script>").expect("script start") + "<script>".len();
        let script_end = html.rfind("</script>").expect("script end");
        let bridge_js = &html[script_start..script_end];

        let harness = r#"
const vm = require('vm');
const bridgeJs = process.env.BRIDGE_JS;
const events = [];
const canvasListeners = {};
const windowListeners = {};
let fakeNow = 1000;
const ctx = {
  setTransform() {}, fillRect() {}, strokeRect() {}, drawImage() {},
  save() {}, restore() {}, arc() {}, fill() {}, beginPath() {},
  moveTo() {}, lineTo() {}, closePath() {}, stroke() {},
  fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1,
};
const canvas = {
  clientWidth: 256, clientHeight: 256, width: 256, height: 256,
  getContext() { return ctx; },
  addEventListener(type, fn) { canvasListeners[type] = fn; },
  getBoundingClientRect() { return { left: 0, top: 0, width: 256, height: 256 }; },
};
const FakeDate = { now: () => fakeNow };
const sandbox = {
  window: {
    devicePixelRatio: 1,
    addEventListener(type, fn) { windowListeners[type] = fn; },
    ipc: { postMessage(raw) { events.push(JSON.parse(raw)); } },
  },
  document: { getElementById() { return canvas; } },
  Image: class {},
  Date: FakeDate,
  Math, Number, String, Array, Object, Set, Map, JSON, isFinite,
};
sandbox.window.window = sandbox.window;
vm.runInNewContext(bridgeJs, sandbox);

// Drag 1: move twice within 80ms -> only 1 previewCamera; move again after +100ms -> 2nd previewCamera; cancel -> clear previewCamera, 0 regionChange!
canvasListeners.pointerdown({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 128, clientY: 128 });
windowListeners.pointermove({ pointerId: 1, clientX: 100, clientY: 128 });
fakeNow += 20;
windowListeners.pointermove({ pointerId: 1, clientX: 80, clientY: 128 });
let previews = events.filter((e) => e.name === 'previewCamera');
let regions = events.filter((e) => e.name === 'regionChange');
if (previews.length !== 1) throw new Error('expected 1 throttled previewCamera, got ' + JSON.stringify(previews));
if (regions.length !== 0) throw new Error('expected 0 regionChange during drag');

fakeNow += 100;
windowListeners.pointermove({ pointerId: 1, clientX: 60, clientY: 128 });
previews = events.filter((e) => e.name === 'previewCamera');
if (previews.length !== 2) throw new Error('expected 2nd previewCamera after throttle window, got ' + previews.length);

windowListeners.pointercancel({ pointerId: 1 });
previews = events.filter((e) => e.name === 'previewCamera');
regions = events.filter((e) => e.name === 'regionChange');
if (previews.length !== 3 || previews[2].data.clear !== true) {
  throw new Error('expected previewCamera clear on pointercancel, got ' + JSON.stringify(previews));
}
if (regions.length !== 0) throw new Error('expected 0 regionChange after pointercancel');

// Drag 2: move + pointerup -> previewCamera during drag, then single regionChange on pointerup!
events.length = 0;
fakeNow += 200;
canvasListeners.pointerdown({ pointerId: 2, pointerType: 'mouse', button: 0, clientX: 128, clientY: 128 });
windowListeners.pointermove({ pointerId: 2, clientX: 90, clientY: 128 });
windowListeners.pointerup({ pointerId: 2, clientX: 90, clientY: 128 });
previews = events.filter((e) => e.name === 'previewCamera');
regions = events.filter((e) => e.name === 'regionChange');
if (previews.length !== 1 || regions.length !== 1) {
  throw new Error('expected 1 preview + 1 regionChange on drag commit, got ' + JSON.stringify(events));
}
console.log('OK');
"#;
        let out = Command::new("node")
            .arg("-e")
            .arg(harness)
            .env("BRIDGE_JS", bridge_js)
            .output()
            .expect("run node previewCamera harness");
        assert!(
            out.status.success(),
            "node previewCamera harness failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        // Part B: Headless MapView(Native) drives host tile prefetching on previewCamera without emitting public RegionChange.
        let server = LocalTileServer::start([55, 145, 220, 255]);
        *NATIVE_PREVIEW_TPL.lock().expect("lock tpl") = Some(server.url_template());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<NativePreviewCameraApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(320.0), Points(340.0));

        let latest_tile_data: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let tile_data_obs = Arc::clone(&latest_tile_data);
        let mut app = nsh_testing::Headless::start(cfg).expect("start native preview app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::ComponentProps { props, .. } = item {
                    for (name, value) in props {
                        if name.as_ref() == "tileData"
                            && let Some(serde_json::Value::Object(map)) = value
                        {
                            let mut out = HashMap::new();
                            for (k, v) in map {
                                if let Some(s) = v.as_str() {
                                    out.insert(k.clone(), s.to_owned());
                                }
                            }
                            *tile_data_obs.lock().expect("lock tile_data") = out;
                        }
                    }
                }
            }
        });

        app.wait_for("native_region_changes=0").expect("initial render");
        let west_tile = lng_lat_to_tile(LngLat::new(-90.0, 0.0), 4).unwrap();
        let west_url = expand_tile_url(&server.url_template(), west_tile).unwrap();
        let east_tile = lng_lat_to_tile(LngLat::new(90.0, 0.0), 4).unwrap();
        let east_url = expand_tile_url(&server.url_template(), east_tile).unwrap();
        assert_ne!(west_url, east_url);

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30))
                .expect("pump initial west tile");
            if latest_tile_data.lock().expect("lock").contains_key(&west_url) {
                break;
            }
            assert!(Instant::now() < deadline, "initial west tileData must load");
        }

        // Send previewCamera for East region -> host loads East tile into tileData, public RegionChange stays 0!
        app.native_event(
            "label:Interactive Map",
            "previewCamera",
            serde_json::json!({
                "center": { "lng": 90.0, "lat": 0.0 },
                "zoom": 4.0,
                "_nshExtSeq": 0
            }),
        )
        .expect("emit previewCamera");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30))
                .expect("pump east preview tile");
            if latest_tile_data.lock().expect("lock").contains_key(&east_url) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "previewCamera must trigger host tile fetch for dragged East region"
            );
        }
        app.wait_for("native_region_changes=0")
            .expect("previewCamera must NOT emit public RegionChange");

        // Clear previewCamera (simulating pointercancel) -> tileData reverts to committed West tile, RegionChange still 0!
        app.native_event(
            "label:Interactive Map",
            "previewCamera",
            serde_json::json!({ "clear": true, "_nshExtSeq": 0 }),
        )
        .expect("emit previewCamera clear");
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump clear preview");
            let td = latest_tile_data.lock().expect("lock");
            if td.contains_key(&west_url) && !td.contains_key(&east_url) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "clearing previewCamera must restore committed West tileData"
            );
        }
        app.wait_for("native_region_changes=0")
            .expect("clearing previewCamera must NOT emit public RegionChange");

        // FlyCenter bumps _nshExtSeq to 1; a stale previewCamera with _nshExtSeq 0 must be ignored!
        app.press("FlyCenter").expect("fly to center");
        app.wait_for("native_region_changes=1")
            .expect("fly emits 1 region change");
        let center_tile = lng_lat_to_tile(LngLat::new(0.0, 0.0), 4).unwrap();
        let center_url = expand_tile_url(&server.url_template(), center_tile).unwrap();
        app.native_event(
            "label:Interactive Map",
            "previewCamera",
            serde_json::json!({
                "center": { "lng": 90.0, "lat": 0.0 },
                "zoom": 4.0,
                "_nshExtSeq": 0
            }),
        )
        .expect("emit stale previewCamera");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump center tile");
            let td = latest_tile_data.lock().expect("lock");
            if td.contains_key(&center_url) && !td.contains_key(&east_url) {
                break;
            }
            assert!(Instant::now() < deadline, "stale previewCamera must be ignored after fly_to");
        }
    }

    static MODE_SWITCH_TPL: Mutex<Option<String>> = Mutex::new(None);

    struct ModeSwitchPreviewApp;

    impl Component for ModeSwitchPreviewApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = signal(MODE_SWITCH_TPL.lock().expect("lock tpl").clone());
            let mode = signal(MapRenderMode::Native);

            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("mode={:?}", mode.get())))
                .child(
                    view()
                        .px_2()
                        .py_1()
                        .on_press(move || mode.set(MapRenderMode::Raster))
                        .child(text("SwitchToRaster")),
                )
                .child(
                    map_view()
                        .center(LngLat::new(-90.0, 0.0))
                        .zoom(4.0)
                        .tile_url_template(tpl)
                        .mode(mode)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0)),
                )
        }
    }

    #[test]
    fn native_to_raster_mode_switch_clears_preview_camera_and_fetches_raster_tiles() {
        let west_z4 = lng_lat_to_tile(LngLat::new(-90.0, 0.0), 4).unwrap();
        let east_z4 = lng_lat_to_tile(LngLat::new(90.0, 0.0), 4).unwrap();
        let west_z5 = lng_lat_to_tile(LngLat::new(-90.0, 0.0), 5).unwrap();

        let west_z4_color = [30u8, 120, 210, 255];
        let east_z4_color = [210u8, 60, 40, 255];
        let west_z5_color = [45u8, 200, 95, 255];

        let west_z4_png = Arc::new(encode_solid_png(16, 16, west_z4_color));
        let east_z4_png = Arc::new(encode_solid_png(16, 16, east_z4_color));
        let west_z5_png = Arc::new(encode_solid_png(16, 16, west_z5_color));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mode switch server");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let w4_bg = Arc::clone(&west_z4_png);
        let e4_bg = Arc::clone(&east_z4_png);
        let w5_bg = Arc::clone(&west_z5_png);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            let body = if path == format!("/tiles/4/{}/{}.png", west_z4.x, west_z4.y)
                                || path.starts_with("/tiles/4/3/")
                                || path.starts_with("/tiles/4/4/")
                            {
                                w4_bg.as_slice()
                            } else if path.starts_with("/tiles/5/") {
                                w5_bg.as_slice()
                            } else {
                                e4_bg.as_slice()
                            };
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(body);
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        let tpl = format!("http://{addr}/tiles/{{z}}/{{x}}/{{y}}.png");
        *MODE_SWITCH_TPL.lock().expect("lock tpl") = Some(tpl.clone());

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<ModeSwitchPreviewApp>());
        cfg.environment.os = nsh_core::platform::Os::Linux;
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg.viewport = nsh_core::geometry::Size::new(Points(320.0), Points(340.0));

        let latest_tile_data: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let tile_data_obs = Arc::clone(&latest_tile_data);
        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);

        let mut app = nsh_testing::Headless::start(cfg).expect("start mode switch app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                match item {
                    MountItem::ComponentProps { props, .. } => {
                        for (name, value) in props {
                            if name.as_ref() == "tileData"
                                && let Some(serde_json::Value::Object(map)) = value
                            {
                                let mut out = HashMap::new();
                                for (k, v) in map {
                                    if let Some(s) = v.as_str() {
                                        out.insert(k.clone(), s.to_owned());
                                    }
                                }
                                *tile_data_obs.lock().expect("lock tile_data") = out;
                            }
                        }
                    },
                    MountItem::Image {
                        source: Some(src), ..
                    } => {
                        if let Some(data) = &src.data
                            && let Some((w, h, bytes)) = data.rgba()
                        {
                            *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                        }
                    },
                    _ => {},
                }
            }
        });

        app.wait_for("mode=Native").expect("initial Native mode");
        let east_url = expand_tile_url(&tpl, east_z4).unwrap();

        // Send previewCamera to East (90, 0) while in Native mode without committing pointerup.
        app.native_event(
            "label:Interactive Map",
            "previewCamera",
            serde_json::json!({
                "center": { "lng": 90.0, "lat": 0.0 },
                "zoom": 4.0,
                "_nshExtSeq": 0
            }),
        )
        .expect("emit previewCamera to East");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump east preview");
            if latest_tile_data.lock().expect("lock").contains_key(&east_url) {
                break;
            }
            assert!(Instant::now() < deadline, "East preview tile must load in Native mode");
        }

        // Switch mid-drag from Native to Raster: stale East preview_camera must be cleared so
        // Raster renders committed West (-90, 0) z4 tile!
        app.press("SwitchToRaster").expect("switch to Raster mode");
        app.wait_for("mode=Raster").expect("mode changed to Raster");

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump raster west z4");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(w, h, b)| {
                    *w == 256
                        && *h == 256
                        && b[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4] == west_z4_color
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Raster mode must clear stale preview_camera and render committed West z4 tile"
            );
        }

        // Zoom in via Raster wheel to z5 -> must fetch and composite z5 tile (west_z5_color)!
        let _ = west_z5;
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(-120.0)))
            .expect("wheel zoom in Raster mode");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30)).expect("pump raster west z5");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(w, h, b)| {
                    *w == 256
                        && *h == 256
                        && b[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4] == west_z5_color
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Raster wheel zoom after Native->Raster switch must fetch and composite z5 tile"
            );
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn tile_cache_budget_failure_never_evicts_unpinned_entries() {
        let tile_4k = DecodedTile {
            width: 32,
            height: 32,
            rgba: Arc::from(vec![42u8; 32 * 32 * 4]), // 4096 bytes
        };
        let tile_8k = DecodedTile {
            width: 64,
            height: 32,
            rgba: Arc::from(vec![84u8; 64 * 32 * 4]), // 8192 bytes
        };

        // 1. try_insert failing because pinned_bytes + entry_bytes > max_bytes must NOT evict unpinned entry.
        let mut cache = nsh_map::TileCache::new(8, None).with_max_bytes(10_000);
        let mut pinned = HashSet::new();
        pinned.insert("https://t/pinned.png".to_owned());
        cache.set_pinned(pinned);

        cache
            .try_insert("https://t/pinned.png".to_owned(), tile_4k.clone(), None)
            .expect("insert pinned 4096B");
        cache
            .try_insert("https://t/unpinned.png".to_owned(), tile_4k.clone(), None)
            .expect("insert unpinned 4096B");
        let before_bytes = cache.total_bytes();
        assert_eq!(before_bytes, 8_192);

        let err = cache
            .try_insert("https://t/too-big.png".to_owned(), tile_8k, None)
            .expect_err("pinned 4096 + incoming 8192 > 10000 must fail");
        assert!(
            matches!(&err, MapError::TileFetch { message, .. } if message.contains("byte budget")),
            "expected byte budget error, got {err:?}"
        );
        assert_eq!(cache.total_bytes(), before_bytes, "total_bytes must be unchanged");
        assert!(
            cache.get("https://t/unpinned.png").is_some(),
            "failed try_insert must not evict unpinned entries"
        );
        assert!(cache.get("https://t/pinned.png").is_some());

        // 2. get_data_url whose cached base64 string cannot fit alongside pinned entries must NOT evict unpinned entries.
        let fake_png = vec![7u8; 3_000]; // base64 data URL length = 22 + 4000 = 4022 bytes
        let small_tile = DecodedTile {
            width: 16,
            height: 16,
            rgba: Arc::from(vec![11u8; 16 * 16 * 4]), // 1024 bytes
        };
        let mut data_cache = nsh_map::TileCache::new(8, None).with_max_bytes(12_000);
        let mut data_pinned = HashSet::new();
        data_pinned.insert("https://t/p.png".to_owned());
        data_pinned.insert("https://t/target.png".to_owned());
        data_cache.set_pinned(data_pinned);

        // p = 4096B, target = 4096 + 3000 = 7096B, unpinned = 1024B -> Wait: 4096+7096+1024 = 12216 > 12000;
        // use max_bytes = 13_000 so all three fit (total = 12_216B), while pinned_other(4096) + target(7096) + data_url(4022) = 15_214 > 13_000!
        let mut data_cache = data_cache.with_max_bytes(13_000);
        data_cache
            .try_insert("https://t/p.png".to_owned(), tile_4k.clone(), None)
            .expect("insert pinned p");
        data_cache
            .try_insert("https://t/target.png".to_owned(), tile_4k, Some(&fake_png))
            .expect("insert pinned target with encoded bytes");
        data_cache
            .try_insert("https://t/u.png".to_owned(), small_tile, None)
            .expect("insert unpinned u");
        let bytes_before_data_url = data_cache.total_bytes();
        assert_eq!(bytes_before_data_url, 4_096 + 4_096 + 3_000 + 1_024);

        let url_out = data_cache
            .get_data_url("https://t/target.png")
            .expect("get_data_url must still return encoded data URL");
        assert!(url_out.starts_with("data:image/png;base64,"));
        assert_eq!(
            data_cache.total_bytes(),
            bytes_before_data_url,
            "uncacheable data URL must not change total_bytes or exceed budget"
        );
        assert!(
            data_cache.get("https://t/u.png").is_some(),
            "get_data_url over pinned budget must not evict unpinned entry"
        );
    }

    static NESTED_ASSET_ERRS: AtomicUsize = AtomicUsize::new(0);

    struct NestedAssetDirsApp;

    impl Component for NestedAssetDirsApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            view().size_full().child(
                map_view()
                    .center(LngLat::new(0.0, 0.0))
                    .zoom(0.0)
                    .tile_url_template(Some("asset:/tiles/{z}/{x}/{y}.png".to_owned()))
                    .mode(MapRenderMode::Raster)
                    .render_width(Some(256))
                    .render_height(Some(256))
                    .flex_shrink_0()
                    .w(px(256.0))
                    .h(px(256.0))
                    .on_tile_error(move |ev: &MapViewEvent| {
                        if matches!(ev, MapViewEvent::TileError { .. }) {
                            NESTED_ASSET_ERRS.fetch_add(1, Ordering::Relaxed);
                        }
                    }),
            )
        }
    }

    #[test]
    fn nested_directory_assets_resolve_across_fallback_dirs_and_reject_invalid_segments() {
        let empty_dir = tempfile::tempdir().expect("empty dir");
        let real_dir = tempfile::tempdir().expect("real dir");
        let outside_dir = tempfile::tempdir().expect("outside dir");

        let tile_color = [44u8, 178, 122, 255];
        let tile_png = encode_solid_png(16, 16, tile_color);
        let nested_tile = real_dir.path().join("tiles").join("0").join("0").join("0.png");
        std::fs::create_dir_all(nested_tile.parent().unwrap()).expect("create nested dirs");
        std::fs::write(&nested_tile, &tile_png).expect("write nested tile");

        // 1. Direct fetch_tile_bytes_and_decode with AssetBase::Directory and AssetBase::Directories fallback.
        let sys_single =
            System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_asset_base(Some(nsh_core::image::AssetBase::Directory(real_dir.path().to_path_buf())));
        let sys_multi =
            System::new(Arc::new(Access::all()), None, TrustedPaths::default(), Quotas::default())
                .with_asset_base(Some(nsh_core::image::AssetBase::Directories(vec![
                    empty_dir.path().to_path_buf(),
                    real_dir.path().to_path_buf(),
                ])));

        for sys in [&sys_single, &sys_multi] {
            let (tile, _) = fetch_tile_bytes_and_decode("asset:/tiles/0/0/0.png", sys, 2_000)
                .expect("nested asset:/tiles/0/0/0.png must resolve");
            assert_eq!(&tile.rgba[0..4], &tile_color);

            let (tile_q, _) = fetch_tile_bytes_and_decode("asset:/tiles/0/0/0.png?v=1", sys, 2_000)
                .expect("nested asset:/tiles/0/0/0.png?v=1 must resolve");
            assert_eq!(&tile_q.rgba[0..4], &tile_color);
        }

        // 2. Traversal & invalid segments (.., \, escaping symlink) return AccessDenied.
        for bad_url in [
            "asset:/tiles/../secret.png",
            "asset:/tiles/..",
            "asset:/tiles\\0.png",
        ] {
            let err = fetch_tile_bytes_and_decode(bad_url, &sys_multi, 2_000)
                .expect_err("traversal or invalid segment must be rejected");
            assert!(
                matches!(err, MapError::AccessDenied { .. }),
                "expected AccessDenied for `{bad_url}`, got {err:?}"
            );
        }

        #[cfg(unix)]
        {
            let secret = outside_dir.path().join("secret.png");
            std::fs::write(&secret, &tile_png).expect("write outside secret");
            let escape_link = real_dir.path().join("tiles").join("escape.png");
            std::os::unix::fs::symlink(&secret, &escape_link).expect("create escaping symlink");
            let err = fetch_tile_bytes_and_decode("asset:/tiles/escape.png", &sys_multi, 2_000)
                .expect_err("escaping symlink must be rejected");
            assert!(
                matches!(err, MapError::AccessDenied { .. }),
                "expected AccessDenied for escaping symlink, got {err:?}"
            );
        }
        let _ = &outside_dir;

        // 3. Headless <MapView> with AssetBase::Directories(vec![empty_dir, real_dir]) loads and composites nested tile without TileError.
        NESTED_ASSET_ERRS.store(0, Ordering::Relaxed);
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<NestedAssetDirsApp>());
        cfg.context = EngineContext::default().with(nsh_core::image::AssetBase::Directories(vec![
            empty_dir.path().to_path_buf(),
            real_dir.path().to_path_buf(),
        ]));
        cfg.viewport = nsh_core::geometry::Size::new(Points(280.0), Points(280.0));

        let latest_rgba: CapturedFrame = Arc::new(Mutex::new(None));
        let rgba_obs = Arc::clone(&latest_rgba);
        let mut app = nsh_testing::Headless::start(cfg).expect("start nested asset dirs app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, bytes)) = data.rgba()
                {
                    *rgba_obs.lock().expect("lock rgba") = Some((w, h, bytes.to_vec()));
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            app.wait(Duration::from_millis(30))
                .expect("pump nested asset tile");
            if latest_rgba
                .lock()
                .expect("lock rgba")
                .as_ref()
                .is_some_and(|(w, h, b)| {
                    *w == 256
                        && *h == 256
                        && b[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4] == tile_color
                })
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Headless MapView must load and composite nested asset:/tiles/0/0/0.png from fallback dir"
            );
        }
        assert_eq!(
            NESTED_ASSET_ERRS.load(Ordering::Relaxed),
            0,
            "fallback directory asset loading must emit zero TileError"
        );
    }

    static RECOVERY_BIG_TPL: Mutex<Option<String>> = Mutex::new(None);
    static RECOVERY_SMALL_TPL: Mutex<Option<String>> = Mutex::new(None);
    static RECOVERY_CAUGHT_ERR: Mutex<Option<String>> = Mutex::new(None);
    static RECOVERY_BUDGET_ERRS: AtomicUsize = AtomicUsize::new(0);

    struct NativeBudgetRecoveryApp;

    impl Component for NativeBudgetRecoveryApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let big_tpl = RECOVERY_BIG_TPL
                .lock()
                .expect("lock big tpl")
                .clone()
                .expect("big tpl set");
            let small_tpl = RECOVERY_SMALL_TPL
                .lock()
                .expect("lock small tpl")
                .clone()
                .expect("small tpl set");

            nsh_core::element::catch_error(
                move || {
                    let tpl = signal(big_tpl.clone());
                    let fallback = small_tpl.clone();
                    let cam = MapCamera {
                        center: LngLat::new(0.0, 0.0),
                        zoom: 5.0,
                        bearing: None,
                        pitch: None,
                    };
                    view().size_full().child(
                        native_map_view()
                            .camera(cam)
                            .tile_url_template(tpl)
                            .on_tile_error(move |_url, message| {
                                if message.contains("byte budget") {
                                    RECOVERY_BUDGET_ERRS.fetch_add(1, Ordering::Relaxed);
                                    if tpl.get_untracked() != fallback {
                                        // Synchronously mutates the bound template signal inside on_tile_error,
                                        // which re-runs the tile pipeline effect & tileData prop binding.
                                        tpl.set(fallback.clone());
                                    }
                                }
                            })
                            .w(px(2048.0))
                            .h(px(1280.0)),
                    )
                },
                |err, _reset| {
                    *RECOVERY_CAUGHT_ERR.lock().expect("lock caught err") = Some(err.message.clone());
                    text(format!("caught={}", err.message))
                },
            )
        }
    }

    #[test]
    fn native_map_view_on_tile_error_reactive_recovery_does_not_reenter_cache_borrow() {
        let big_png = Arc::new(encode_solid_png(1024, 1024, [180, 40, 40, 255]));
        let small_png = Arc::new(encode_solid_png(256, 256, [40, 180, 90, 255]));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind recovery tile server");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let big_bg = Arc::clone(&big_png);
        let small_bg = Arc::clone(&small_png);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(stream.try_clone().expect("clone"));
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
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            let body = if path.starts_with("/big/") {
                                big_bg.as_slice()
                            } else {
                                small_bg.as_slice()
                            };
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(body);
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });

        let big_tpl = format!("http://{addr}/big/{{z}}/{{x}}/{{y}}.png");
        let small_tpl = format!("http://{addr}/small/{{z}}/{{x}}/{{y}}.png");
        *RECOVERY_BIG_TPL.lock().expect("lock big") = Some(big_tpl);
        *RECOVERY_SMALL_TPL.lock().expect("lock small") = Some(small_tpl.clone());
        *RECOVERY_CAUGHT_ERR.lock().expect("lock caught") = None;
        RECOVERY_BUDGET_ERRS.store(0, Ordering::Relaxed);

        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<NativeBudgetRecoveryApp>());
        cfg.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        // 2048x1280 at zoom 5 has 8x5 = 40 distinct tiles (>= 33 needed to exceed 128 MiB at 4 MiB/tile).
        cfg.viewport = nsh_core::geometry::Size::new(Points(2048.0), Points(1280.0));

        let latest_template: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let latest_tile_data: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let tpl_obs = Arc::clone(&latest_template);
        let td_obs = Arc::clone(&latest_tile_data);

        let mut app = nsh_testing::Headless::start(cfg).expect("start native budget recovery app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::ComponentProps { props, .. } = item {
                    for (name, value) in props {
                        if name.as_ref() == "tileUrlTemplate"
                            && let Some(s) = value.as_ref().and_then(|v| v.as_str())
                        {
                            *tpl_obs.lock().expect("lock tpl") = Some(s.to_owned());
                        } else if name.as_ref() == "tileData"
                            && let Some(serde_json::Value::Object(map)) = value
                        {
                            let mut out = HashMap::new();
                            for (k, v) in map {
                                if let Some(s) = v.as_str() {
                                    out.insert(k.clone(), s.to_owned());
                                }
                            }
                            *td_obs.lock().expect("lock td") = out;
                        }
                    }
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(12);
        loop {
            app.wait(Duration::from_millis(40)).expect("pump recovery");
            let caught = RECOVERY_CAUGHT_ERR.lock().expect("lock caught").clone();
            assert!(
                caught.is_none(),
                "reactive recovery in on_tile_error must not panic/trigger catch_error: {caught:?}"
            );
            let saw_budget_err = RECOVERY_BUDGET_ERRS.load(Ordering::Relaxed) > 0;
            let switched_tpl =
                latest_template.lock().expect("lock tpl").as_deref() == Some(small_tpl.as_str());
            let has_small_tiles = latest_tile_data
                .lock()
                .expect("lock td")
                .keys()
                .any(|k| k.contains("/small/"));
            if saw_budget_err && switched_tpl && has_small_tiles {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "expected budget error + switch to small fallback tileUrlTemplate & tileData (errs={}, tpl={:?})",
                RECOVERY_BUDGET_ERRS.load(Ordering::Relaxed),
                latest_template.lock().expect("lock tpl")
            );
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    static UNMOUNT_TPL: Mutex<Option<String>> = Mutex::new(None);
    static UNMOUNT_ON_ERR: AtomicBool = AtomicBool::new(true);
    static UNMOUNT_ERR_COUNT: AtomicUsize = AtomicUsize::new(0);
    static UNMOUNT_SECOND_ERR_COUNT: AtomicUsize = AtomicUsize::new(0);
    static UNMOUNT_CAUGHT_ERR: Mutex<Option<String>> = Mutex::new(None);

    struct UnmountOnTileErrorApp;

    impl Component for UnmountOnTileErrorApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let tpl = UNMOUNT_TPL
                .lock()
                .expect("lock unmount tpl")
                .clone()
                .expect("unmount tpl set");
            let should_unmount = UNMOUNT_ON_ERR.load(Ordering::Relaxed);

            nsh_core::element::catch_error(
                move || {
                    let show_map = signal(true);
                    let tpl_inner = tpl.clone();
                    view().size_full().child(nsh_core::element::when(
                        move || show_map.get(),
                        move || {
                            let cam = MapCamera {
                                center: LngLat::new(0.0, 0.0),
                                zoom: 1.0,
                                bearing: None,
                                pitch: None,
                            };
                            native_map_view()
                                .camera(cam)
                                .tile_url_template(tpl_inner.clone())
                                .on_tile_error(move |_url, _msg| {
                                    UNMOUNT_ERR_COUNT.fetch_add(1, Ordering::Relaxed);
                                    if should_unmount {
                                        show_map.set(false);
                                    }
                                })
                                .on_tile_error(move |_url, _msg| {
                                    UNMOUNT_SECOND_ERR_COUNT.fetch_add(1, Ordering::Relaxed);
                                })
                                .w(px(512.0))
                                .h(px(512.0))
                        },
                    ))
                },
                |err, _reset| {
                    *UNMOUNT_CAUGHT_ERR.lock().expect("lock caught") = Some(err.message.clone());
                    text(format!("caught={}", err.message))
                },
            )
        }
    }

    fn start_four_tile_barrier_server(
        ok_png: Vec<u8>,
    ) -> (std::net::SocketAddr, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 4-tile barrier server");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let ok_png = Arc::new(ok_png);
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let handle = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let png = Arc::clone(&ok_png);
                        let barrier = Arc::clone(&barrier);
                        workers.push(std::thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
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
                                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_owned();
                                // Hold all 4 zoom-1 responses so they are flushed together into the same rx batch.
                                barrier.wait();
                                if path == "/tiles/1/0/0.png" {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        png.len()
                                    );
                                    let _ = stream.write_all(hdr.as_bytes());
                                    let _ = stream.write_all(&png);
                                } else {
                                    let _ = stream.write_all(
                                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                    );
                                }
                            }
                        }));
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });
        (addr, stop, handle)
    }

    #[test]
    fn unmounting_native_map_view_in_on_tile_error_stops_further_callbacks_and_avoids_disposed_signal_panic()
    {
        let ok_png = encode_solid_png(16, 16, [24, 180, 120, 255]);

        // Part A: Unmount NativeMapView inside the first on_tile_error listener when 1x200 + 3x404 arrive together.
        let (addr_a, stop_a, handle_a) = start_four_tile_barrier_server(ok_png.clone());
        *UNMOUNT_TPL.lock().expect("lock tpl") = Some(format!("http://{addr_a}/tiles/{{z}}/{{x}}/{{y}}.png"));
        UNMOUNT_ON_ERR.store(true, Ordering::Relaxed);
        UNMOUNT_ERR_COUNT.store(0, Ordering::Relaxed);
        UNMOUNT_SECOND_ERR_COUNT.store(0, Ordering::Relaxed);
        *UNMOUNT_CAUGHT_ERR.lock().expect("lock caught") = None;

        let mut cfg_a = EngineConfig::new(nsh_testing::windowed_root::<UnmountOnTileErrorApp>());
        cfg_a.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg_a.viewport = nsh_core::geometry::Size::new(Points(512.0), Points(512.0));
        let mut app_a = nsh_testing::Headless::start(cfg_a).expect("start unmount app");

        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            app_a.wait(Duration::from_millis(30)).expect("pump unmount batch");
            if UNMOUNT_ERR_COUNT.load(Ordering::Relaxed) >= 1 {
                break;
            }
            assert!(Instant::now() < deadline, "expected first on_tile_error callback");
        }
        // Pump additional ticks to confirm remaining batched 404s & 200 tile_revision update do NOT fire or panic.
        for _ in 0..5 {
            app_a.wait(Duration::from_millis(30)).expect("pump post-unmount");
        }
        assert_eq!(
            UNMOUNT_ERR_COUNT.load(Ordering::Relaxed),
            1,
            "unmounting in on_tile_error must stop further error callbacks from the same batch"
        );
        assert_eq!(
            UNMOUNT_SECOND_ERR_COUNT.load(Ordering::Relaxed),
            0,
            "subsequent listeners on unmounted NativeMapView must not fire"
        );
        assert!(
            UNMOUNT_CAUGHT_ERR.lock().expect("lock caught").is_none(),
            "unmounting in on_tile_error must not panic on disposed tile_revision signal: {:?}",
            UNMOUNT_CAUGHT_ERR.lock().expect("lock caught")
        );
        stop_a.store(true, Ordering::Relaxed);
        let _ = handle_a.join();

        // Part B: Control group keeping show_map = true receives all 3 404 errors and loads the 200 tile.
        let (addr_b, stop_b, handle_b) = start_four_tile_barrier_server(ok_png);
        let ok_tile_url = format!("http://{addr_b}/tiles/1/0/0.png");
        *UNMOUNT_TPL.lock().expect("lock tpl") = Some(format!("http://{addr_b}/tiles/{{z}}/{{x}}/{{y}}.png"));
        UNMOUNT_ON_ERR.store(false, Ordering::Relaxed);
        UNMOUNT_ERR_COUNT.store(0, Ordering::Relaxed);
        UNMOUNT_SECOND_ERR_COUNT.store(0, Ordering::Relaxed);
        *UNMOUNT_CAUGHT_ERR.lock().expect("lock caught") = None;

        let mut cfg_b = EngineConfig::new(nsh_testing::windowed_root::<UnmountOnTileErrorApp>());
        cfg_b.network = Some(Arc::new(nsh_testing::UreqNetwork::new()));
        cfg_b.viewport = nsh_core::geometry::Size::new(Points(512.0), Points(512.0));
        let latest_tile_data: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let td_obs = Arc::clone(&latest_tile_data);
        let mut app_b = nsh_testing::Headless::start(cfg_b).expect("start control app");
        app_b.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::ComponentProps { props, .. } = item {
                    for (name, value) in props {
                        if name.as_ref() == "tileData"
                            && let Some(serde_json::Value::Object(map)) = value
                        {
                            let mut out = HashMap::new();
                            for (k, v) in map {
                                if let Some(s) = v.as_str() {
                                    out.insert(k.clone(), s.to_owned());
                                }
                            }
                            *td_obs.lock().expect("lock td") = out;
                        }
                    }
                }
            }
        });

        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            app_b.wait(Duration::from_millis(30)).expect("pump control batch");
            let errs = UNMOUNT_ERR_COUNT.load(Ordering::Relaxed);
            let has_ok = latest_tile_data
                .lock()
                .expect("lock td")
                .contains_key(&ok_tile_url);
            if errs == 3 && has_ok {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "control group must report all 3 errors and load ok tile (errs={errs}, has_ok={has_ok})"
            );
        }
        assert_eq!(UNMOUNT_SECOND_ERR_COUNT.load(Ordering::Relaxed), 3);
        assert!(UNMOUNT_CAUGHT_ERR.lock().expect("lock caught").is_none());
        stop_b.store(true, Ordering::Relaxed);
        let _ = handle_b.join();
    }

    struct NanWheelRasterApp;

    impl Component for NanWheelRasterApp {
        type Props = ();
        type Event = NoEvent;

        fn view(_: (), _: Scope<NoEvent>) -> impl nsh_core::element::IntoElement {
            let changes = signal(0u32);
            let last_zoom = signal(2.0f64);
            view()
                .size_full()
                .flex_col()
                .child(text(move || format!("wheel_state={}|{:.1}", changes.get(), last_zoom.get())))
                .child(
                    map_view()
                        .center(LngLat::new(0.0, 0.0))
                        .zoom(2.0)
                        .mode(MapRenderMode::Raster)
                        .interactive(true)
                        .render_width(Some(256))
                        .render_height(Some(256))
                        .flex_shrink_0()
                        .w(px(256.0))
                        .h(px(256.0))
                        .on_region_change(move |ev: &MapViewEvent| {
                            if let MapViewEvent::RegionChange { camera } = ev {
                                changes.update(|c| *c = c.saturating_add(1));
                                last_zoom.set(camera.zoom);
                            }
                        }),
                )
        }
    }

    #[test]
    fn nan_wheel_delta_on_raster_map_view_does_not_corrupt_camera_or_canvas() {
        let mut cfg = EngineConfig::new(nsh_testing::windowed_root::<NanWheelRasterApp>());
        cfg.environment.os = nsh_core::platform::Os::Linux;
        cfg.viewport = nsh_core::geometry::Size::new(Points(300.0), Points(320.0));

        let latest_size: Arc<Mutex<Option<(u32, u32)>>> = Arc::new(Mutex::new(None));
        let size_obs = Arc::clone(&latest_size);
        let mut app = nsh_testing::Headless::start(cfg).expect("start nan wheel app");
        app.observe(move |_, batch| {
            for item in &batch.items {
                if let MountItem::Image {
                    source: Some(src), ..
                } = item
                    && let Some(data) = &src.data
                    && let Some((w, h, _)) = data.rgba()
                {
                    *size_obs.lock().expect("lock size") = Some((w, h));
                }
            }
        });

        app.wait_for("wheel_state=0|2.0").expect("initial state");
        assert_eq!(*latest_size.lock().expect("lock size"), Some((256, 256)));

        // Dispatch NaN wheel delta -> must be ignored without emitting RegionChange or collapsing canvas to 1x1.
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(f32::NAN)))
            .expect("dispatch NaN wheel event");
        app.wait(Duration::from_millis(50)).expect("pump after NaN wheel");
        app.wait_for("wheel_state=0|2.0")
            .expect("NaN wheel delta must not trigger RegionChange or corrupt zoom");
        assert_eq!(
            *latest_size.lock().expect("lock size"),
            Some((256, 256)),
            "NaN wheel delta must not collapse Raster canvas to 1x1"
        );

        // Subsequent valid wheel delta zooms cleanly from 2.0 -> 3.0.
        app.wheel("label:Interactive Map", Point::new(Points(0.0), Points(-120.0)))
            .expect("dispatch valid wheel event");
        app.wait_for("wheel_state=1|3.0")
            .expect("valid wheel delta after NaN must zoom normally to 3.0");
        assert_eq!(*latest_size.lock().expect("lock size"), Some((256, 256)));
    }
}

mod portable_raster_e2e {
    use std::sync::Arc;

    use nsh_map::{
        DecodedTile, GeoJsonDocument, LngLat, MapCamera, MapMarker, MapPolyline, ScreenPoint, TileCache,
        ViewportSize, composite_map_rgba, hit_test_markers, lng_lat_to_screen, screen_to_lng_lat,
        visible_tiles,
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
        }];
        let lines = vec![MapPolyline {
            id: "edge".to_owned(),
            points: vec![LngLat::new(-180.0, -10.0), LngLat::new(180.0, 10.0)],
            color: Some("#0000ff".to_owned()),
            width: Some(4.0),
        }];

        let tile_pairs: Vec<_> = placements.into_iter().map(|p| (p, tile.clone())).collect();
        let rgba = composite_map_rgba(
            vp,
            cam,
            &tile_pairs,
            Some(&gj),
            &lines,
            &markers,
            [0, 0, 0, 255],
            [0, 0, 0, 0],
        )
        .expect("composite portable raster");
        assert_eq!(rgba.len(), 256 * 256 * 4);
        assert_eq!(&rgba[(128 * 256 + 128) * 4..(128 * 256 + 128) * 4 + 4], &[255, 255, 255, 255]);

        let hit = hit_test_markers(ScreenPoint::new(128.0, 128.0), &markers, cam, vp, 14.0)
            .expect("hit test")
            .expect("marker hit");
        assert_eq!(hit.id, "origin");
    }
}
