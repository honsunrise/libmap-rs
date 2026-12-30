//! NSH capability-authorized slippy-map tile resolution and fetching layered over [`libmap_rs::tiles`].

use std::path::PathBuf;
use std::sync::Arc;

pub use libmap_rs::tiles::{
    DEFAULT_TILE_CACHE_MAX_BYTES, DecodedTile, MAX_TILE_BYTES, TILE_USER_AGENT, TileCache, decode_tile_bytes,
    expand_tile_url, fetch_http_tile, fetch_http_tile_with_policy, file_url_to_local_path, read_bounded_file,
    read_contained_asset, read_contained_asset_from_dirs, strip_uri_query_fragment,
};
use nsh_core::access::Access;
use nsh_core::element::{RefuseConnections, System};
use nsh_core::image::AssetBase;

use crate::error::MapError;

/// Verifies that `sys` permits accessing `url` according to NSH network/filesystem capabilities.
pub fn authorize_tile_url(url: &str, sys: &System) -> Result<(), MapError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        let normalized = sys
            .access
            .http_url("GET", url)
            .ok_or_else(|| MapError::AccessDenied {
                permission: "network",
                resource: url.to_owned(),
                message: format!("network capability does not allow GET {url}"),
            })?;
        check_connection_policy(&normalized, sys.refuse_connections.as_ref())?;
        return Ok(());
    }

    if url.starts_with("file://") {
        let local_path = file_url_to_local_path(url)?;
        resolve_readable_file(url, &local_path, sys)?;
        return Ok(());
    }

    if let Some(asset_rel) = url.strip_prefix("asset:/") {
        let asset_path = strip_uri_query_fragment(url);
        if !nsh_core::access::is_inside_assets(asset_path) {
            return Err(MapError::AccessDenied {
                permission: "fs",
                resource: url.to_owned(),
                message: format!("asset URI escapes bundled directory: {url}"),
            });
        }
        if !sys.access.allows_http("GET", url) {
            return Err(MapError::AccessDenied {
                permission: "network",
                resource: url.to_owned(),
                message: format!("asset access denied for {url}"),
            });
        }
        if let Some(AssetBase::Http(base_url)) = &sys.asset_base {
            let rel = asset_rel.trim_start_matches('/');
            let resolved = format!("{}/{rel}", base_url.trim_end_matches('/'));
            let normalized = sys
                .access
                .http_url("GET", &resolved)
                .ok_or_else(|| MapError::AccessDenied {
                    permission: "network",
                    resource: resolved.clone(),
                    message: format!("network capability does not allow GET {resolved}"),
                })?;
            check_connection_policy(&normalized, sys.refuse_connections.as_ref())?;
        }
        return Ok(());
    }

    Err(MapError::InvalidInput(format!("unsupported tile URL scheme in `{url}`")))
}

/// Fetches and decodes one tile after pre-validating `sys` on the caller thread,
/// returning raw encoded bytes alongside decoded RGBA8.
pub fn fetch_tile_bytes_and_decode(
    url: &str,
    sys: &System,
    timeout_ms: u64,
) -> Result<(DecodedTile, Vec<u8>), MapError> {
    let resolved_file = authorize_and_resolve_tile(url, sys)?;
    fetch_authorized_tile_with_policy(
        url,
        Arc::clone(&sys.access),
        sys.refuse_connections.as_ref(),
        sys.asset_base.clone(),
        resolved_file,
        timeout_ms,
    )
}

/// Resolved, capability-authorized tile target for component tile loading.
pub(crate) enum AuthorizedTileTarget {
    /// Fetch via NSH `element::fetch` using a WHATWG-normalized HTTP(S) URL.
    Http(String),
    /// Fetch via NSH `element::fetch` using an opaque `asset:/` URI when no `AssetBase` was injected.
    OpaqueAsset(String),
    /// Read bounded local regular file resolved via `System::readable_file`.
    LocalFile(PathBuf),
    /// Read bounded contained asset directly from host-injected `AssetBase::Directory` / `Directories`.
    ContainedAsset { dirs: Vec<PathBuf>, rel: String },
}

/// Authorizes `url` against `sys` on the engine thread and resolves the concrete fetch target.
pub(crate) fn authorize_component_tile(url: &str, sys: &System) -> Result<AuthorizedTileTarget, MapError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        let normalized = sys
            .access
            .http_url("GET", url)
            .ok_or_else(|| MapError::AccessDenied {
                permission: "network",
                resource: url.to_owned(),
                message: format!("network capability does not allow GET {url}"),
            })?
            .into_owned();
        check_connection_policy(&normalized, sys.refuse_connections.as_ref())?;
        return Ok(AuthorizedTileTarget::Http(normalized));
    }

    if url.starts_with("file://") {
        let local_path = file_url_to_local_path(url)?;
        let resolved = resolve_readable_file(url, &local_path, sys)?;
        return Ok(AuthorizedTileTarget::LocalFile(resolved));
    }

    if let Some(asset_rel) = url.strip_prefix("asset:/") {
        let asset_path = strip_uri_query_fragment(url);
        if !nsh_core::access::is_inside_assets(asset_path) {
            return Err(MapError::AccessDenied {
                permission: "fs",
                resource: url.to_owned(),
                message: format!("asset URI escapes bundled directory: {url}"),
            });
        }
        if !sys.access.allows_http("GET", url) {
            return Err(MapError::AccessDenied {
                permission: "network",
                resource: url.to_owned(),
                message: format!("asset access denied for {url}"),
            });
        }
        let rel = asset_rel.trim_start_matches('/');
        let file_rel = strip_uri_query_fragment(rel);
        return match &sys.asset_base {
            Some(AssetBase::Http(base_url)) => {
                let resolved = format!("{}/{rel}", base_url.trim_end_matches('/'));
                let normalized = sys
                    .access
                    .http_url("GET", &resolved)
                    .ok_or_else(|| MapError::AccessDenied {
                        permission: "network",
                        resource: resolved.clone(),
                        message: format!("network capability does not allow GET {resolved}"),
                    })?
                    .into_owned();
                check_connection_policy(&normalized, sys.refuse_connections.as_ref())?;
                Ok(AuthorizedTileTarget::Http(normalized))
            },
            Some(AssetBase::Directory(dir)) => Ok(AuthorizedTileTarget::ContainedAsset {
                dirs: vec![dir.clone()],
                rel: file_rel.to_owned(),
            }),
            Some(AssetBase::Directories(dirs)) => Ok(AuthorizedTileTarget::ContainedAsset {
                dirs: dirs.clone(),
                rel: file_rel.to_owned(),
            }),
            None => Ok(AuthorizedTileTarget::OpaqueAsset(url.to_owned())),
        };
    }

    Err(MapError::InvalidInput(format!("unsupported tile URL scheme in `{url}`")))
}

/// Authorizes `url` against `sys` on the engine thread, resolving any `file://` path.
pub fn authorize_and_resolve_tile(url: &str, sys: &System) -> Result<Option<PathBuf>, MapError> {
    if url.starts_with("file://") {
        let local_path = file_url_to_local_path(url)?;
        return Ok(Some(resolve_readable_file(url, &local_path, sys)?));
    }
    authorize_tile_url(url, sys)?;
    Ok(None)
}

fn resolve_readable_file(url: &str, file_path: &str, sys: &System) -> Result<PathBuf, MapError> {
    sys.readable_file(file_path).map_err(|err| match err.code() {
        Some("ENOENT") => MapError::NotFound(err.message().to_owned()),
        Some(code) if code == nsh_core::element::codes::ACCESS_DENIED || code == "EACCES" => {
            MapError::AccessDenied {
                permission: "fs",
                resource: url.to_owned(),
                message: err.message().to_owned(),
            }
        },
        Some("EISDIR" | "EINVAL") => MapError::InvalidInput(err.message().to_owned()),
        _ => MapError::TileFetch {
            url: url.to_owned(),
            message: err.message().to_owned(),
        },
    })
}

fn check_connection_policy(url: &str, refuse: Option<&RefuseConnections>) -> Result<(), MapError> {
    if let Some(refuse_fn) = refuse {
        let err = refuse_fn(url);
        return Err(MapError::AccessDenied {
            permission: "network",
            resource: url.to_owned(),
            message: err.message().to_owned(),
        });
    }
    Ok(())
}

/// Executes a pre-authorized tile fetch using `Send + Sync` capability state (`Arc<Access>`).
pub fn fetch_authorized_tile(
    url: &str,
    access: Arc<Access>,
    asset_base: Option<AssetBase>,
    resolved_file: Option<PathBuf>,
    timeout_ms: u64,
) -> Result<(DecodedTile, Vec<u8>), MapError> {
    fetch_authorized_tile_with_policy(url, access, None, asset_base, resolved_file, timeout_ms)
}

fn fetch_authorized_tile_with_policy(
    url: &str,
    access: Arc<Access>,
    refuse_connections: Option<&RefuseConnections>,
    asset_base: Option<AssetBase>,
    resolved_file: Option<PathBuf>,
    timeout_ms: u64,
) -> Result<(DecodedTile, Vec<u8>), MapError> {
    if let Some(resolved) = resolved_file {
        let bytes = read_bounded_file(&resolved, url)?;
        let tile = decode_tile_bytes(url, &bytes)?;
        return Ok((tile, bytes));
    }

    if let Some(asset_rel) = url.strip_prefix("asset:/") {
        let asset_path = strip_uri_query_fragment(url);
        if !nsh_core::access::is_inside_assets(asset_path) {
            return Err(MapError::AccessDenied {
                permission: "fs",
                resource: url.to_owned(),
                message: format!("asset URI escapes bundled directory: {url}"),
            });
        }
        let rel = asset_rel.trim_start_matches('/');
        let file_rel = strip_uri_query_fragment(rel);
        if let Some(base) = &asset_base {
            match base {
                AssetBase::Directory(dir) => {
                    let bytes = read_contained_asset(dir, file_rel, url)?;
                    let tile = decode_tile_bytes(url, &bytes)?;
                    return Ok((tile, bytes));
                },
                AssetBase::Directories(dirs) => {
                    let bytes = read_contained_asset_from_dirs(dirs, file_rel, url)?;
                    let tile = decode_tile_bytes(url, &bytes)?;
                    return Ok((tile, bytes));
                },
                AssetBase::Http(base_url) => {
                    let resolved = format!("{}/{rel}", base_url.trim_end_matches('/'));
                    return fetch_nsh_http_tile(&resolved, &access, refuse_connections, timeout_ms);
                },
            }
        }
        return Err(MapError::NotFound(format!("asset base unavailable for {url}")));
    }

    fetch_nsh_http_tile(url, &access, refuse_connections, timeout_ms)
}

fn fetch_nsh_http_tile(
    initial_url: &str,
    access: &Access,
    refuse_connections: Option<&RefuseConnections>,
    timeout_ms: u64,
) -> Result<(DecodedTile, Vec<u8>), MapError> {
    fetch_http_tile_with_policy(initial_url, timeout_ms, |candidate| {
        let normalized = access
            .http_url("GET", candidate)
            .ok_or_else(|| MapError::AccessDenied {
                permission: "network",
                resource: candidate.to_owned(),
                message: format!("network capability does not allow GET {candidate}"),
            })?
            .into_owned();
        check_connection_policy(&normalized, refuse_connections)?;
        Ok(normalized)
    })
}
