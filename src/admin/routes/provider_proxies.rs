//! Per-provider outbound proxy switch (`provider_proxies`).
//!
//! `GET  /admin/api/provider-proxies/:provider_id` → current settings
//! `PUT  /admin/api/provider-proxies/:provider_id` → set mode + ordered proxies
//!
//! The runtime side lives in `services::proxy_pool`; any mutation here clears
//! the pooled clients so the next request picks the new config up immediately.

use std::sync::Arc;

use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::services::proxy_pool::{self, ProxyMode};
use crate::state::AppState;

type ApiError = (StatusCode, Json<serde_json::Value>);

#[derive(Serialize)]
pub struct ProviderProxySettings {
    pub provider_id: String,
    pub mode: String,
    pub proxies: Vec<String>,
}

#[derive(Deserialize)]
pub struct UpdateProviderProxySettings {
    pub mode: String,
    #[serde(default)]
    pub proxies: Vec<String>,
}

pub async fn api_get_provider_proxies(
    State(state): State<Arc<AppState>>,
    Path(provider_id): Path<String>,
) -> Json<ProviderProxySettings> {
    let row = sqlx::query_as::<_, (String, String)>(
        "SELECT mode, proxies FROM provider_proxies WHERE provider_id = $1",
    )
    .bind(&provider_id)
    .fetch_optional(&state.db)
    .await
    .ok()
    .flatten();

    let (mode, proxies) = match row {
        Some((mode, json)) => (
            mode,
            serde_json::from_str::<Vec<String>>(&json).unwrap_or_default(),
        ),
        None => ("off".to_string(), Vec::new()),
    };

    Json(ProviderProxySettings {
        provider_id,
        mode,
        proxies,
    })
}

pub async fn api_put_provider_proxies(
    State(state): State<Arc<AppState>>,
    Path(provider_id): Path<String>,
    Json(req): Json<UpdateProviderProxySettings>,
) -> Result<Json<ProviderProxySettings>, ApiError> {
    let mode = match req.mode.as_str() {
        "off" | "random" | "ordered" | "custom" => req.mode.clone(),
        other => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(json!({ "message": format!("bad mode '{other}' (off|random|ordered)") })),
            ))
        }
    };

    // Keep only ids that actually exist, preserving the caller's order.
    let ids: Vec<String> = if req.proxies.is_empty() {
        Vec::new()
    } else {
        let existing = sqlx::query_scalar::<_, String>("SELECT id FROM proxies WHERE id = ANY($1)")
            .bind(&req.proxies)
            .fetch_all(&state.db)
            .await
            .unwrap_or_default();
        req.proxies
            .iter()
            .filter(|id| existing.contains(id))
            .cloned()
            .collect()
    };

    // `custom` needs an explicit hand-picked list; `ordered`/`random` cover the
    // whole active pool, so an empty selection is fine there.
    if mode == "custom" && ids.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "message": "custom mode needs at least one proxy selected" })),
        ));
    }

    let encoded = serde_json::to_string(&ids).unwrap_or_else(|_| "[]".into());
    sqlx::query(
        "INSERT INTO provider_proxies (provider_id, mode, proxies, updated_at) \
         VALUES ($1, $2, $3, TO_CHAR(NOW(), 'YYYY-MM-DD\"T\"HH24:MI:SS')) \
         ON CONFLICT (provider_id) DO UPDATE SET \
            mode = EXCLUDED.mode, proxies = EXCLUDED.proxies, updated_at = EXCLUDED.updated_at",
    )
    .bind(&provider_id)
    .bind(&mode)
    .bind(&encoded)
    .execute(&state.db)
    .await
    .map_err(|e| {
        tracing::error!(error = %e, provider_id, "provider proxy settings save failed");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "message": "save failed" })),
        )
    })?;

    proxy_pool::invalidate().await;
    tracing::info!(provider_id, mode, proxies = ids.len(), "provider proxy settings updated");

    Ok(Json(ProviderProxySettings {
        provider_id,
        mode,
        proxies: ids,
    }))
}

/// `ProxyMode` is re-exported for callers that only need the enum.
pub fn _mode_marker(mode: ProxyMode) -> &'static str {
    mode.as_str()
}
