// Provider flags — per-provider toggle for features like uncensored mode.
// GET  /admin/api/providers/:id/flags   → list all flags + enabled state
// POST /admin/api/providers/:id/flags   → { flag: "uncensored", enabled: true/false }

use std::sync::Arc;

use axum::{
    extract::{Path, State},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::state::AppState;

#[derive(Serialize)]
pub struct FlagEntry {
    pub flag: String,
    pub enabled: bool,
}

#[derive(Deserialize)]
pub struct ToggleRequest {
    pub flag: String,
    pub enabled: bool,
}

/// GET /admin/api/providers/:id/flags
pub async fn api_get_flags(
    State(state): State<Arc<AppState>>,
    Path(provider_id): Path<String>,
) -> Json<serde_json::Value> {
    let rows: Vec<(String, bool)> =
        sqlx::query_as("SELECT flag, enabled FROM provider_flags WHERE provider_id = $1")
            .bind(&provider_id)
            .fetch_all(&state.db)
            .await
            .unwrap_or_default();

    let flags: Vec<serde_json::Value> = rows
        .into_iter()
        .map(|(flag, enabled)| json!({ "flag": flag, "enabled": enabled }))
        .collect();

    // Always show uncensored flag even if not in DB yet (default false)
    let has_uncensored = flags.iter().any(|f| f["flag"] == "uncensored");
    let mut all_flags = flags;
    if !has_uncensored {
        all_flags.push(json!({ "flag": "uncensored", "enabled": false }));
    }

    // Always show frozen flag even if not in DB yet (default false)
    let has_frozen = all_flags.iter().any(|f| f["flag"] == "frozen");
    if !has_frozen {
        all_flags.push(json!({ "flag": "frozen", "enabled": false }));
    }

    Json(json!({ "provider_id": provider_id, "flags": all_flags }))
}

/// POST /admin/api/providers/:id/flags
/// Body: { "flag": "uncensored", "enabled": true }
pub async fn api_toggle_flag(
    State(state): State<Arc<AppState>>,
    Path(provider_id): Path<String>,
    Json(body): Json<ToggleRequest>,
) -> Json<serde_json::Value> {
    let flag = body.flag.trim().to_lowercase();

    // Only allow known flags
    if !matches!(flag.as_str(), "uncensored" | "frozen") {
        return Json(json!({ "error": format!("Unknown flag: {}", flag) }));
    }

    let result = sqlx::query(
        "INSERT INTO provider_flags (provider_id, flag, enabled) VALUES ($1, $2, $3)
         ON CONFLICT (provider_id, flag) DO UPDATE SET enabled = $3, updated_at = TO_CHAR(NOW(), 'YYYY-MM-DD\"T\"HH24:MI:SS')",
    )
    .bind(&provider_id)
    .bind(&flag)
    .bind(body.enabled)
    .execute(&state.db)
    .await;

    match result {
        Ok(_) => Json(json!({
            "provider_id": provider_id,
            "flag": flag,
            "enabled": body.enabled,
            "message": format!("Flag '{}' {} for provider '{}'", flag, if body.enabled { "enabled" } else { "disabled" }, provider_id)
        })),
        Err(e) => Json(json!({ "error": format!("DB error: {}", e) })),
    }
}
