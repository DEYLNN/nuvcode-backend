use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    Json,
};
use serde::{Deserialize, Serialize};
use sqlx::Row;
use uuid::Uuid;

use crate::state::AppState;

fn default_true() -> bool { true }

#[derive(Deserialize)]
pub struct CreateComboRequest {
    pub name: String,
    pub strategy: Option<String>, // "fallback" | "round_robin" | "balanced"
    pub tiers: Vec<String>,       // ["sop/deepseek-v4-pro", "verb/deepseek-v4-flash-0731"]
    /// Segment the combo belongs to. Defaults to "main"; the Devora workspace
    /// page creates combos with workspace = "devora".
    #[serde(default)]
    pub workspace: Option<String>,
    /// Enable the workspace-wide backup ladder after this route's primary tiers fail.
    #[serde(default = "default_true")]
    pub use_backup: bool,
    /// Optional node namespace.
    /// instead of only `combo/<name>`. The same alias may exist on many nodes.
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub alias: Option<String>,
    /// Optional persona for masked node routes. Empty values leave the route unmasked.
    #[serde(default)]
    pub identity_name: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub identity_map: Option<Vec<(String, String)>>,
    #[serde(default = "default_true")]
    pub sanitize_errors: bool,
}

#[derive(Deserialize)]
pub struct ListCombosQuery {
    pub workspace: Option<String>,
    pub node: Option<String>,
}

#[derive(Serialize)]
pub struct ComboResponse {
    pub id: String,
    pub name: String,
    pub strategy: String,
    pub tiers: Vec<String>,
    /// `is_active` is a BOOLEAN column in Postgres.
    pub is_active: bool,
    pub min_context: i64,
    pub workspace: String,
    /// Namespace + exposed name (`<node>/<alias>`); both NULL for plain combos.
    pub node: Option<String>,
    pub alias: Option<String>,
    pub identity_name: Option<String>,
    pub system_prompt: Option<String>,
    pub identity_map: Option<String>,
    pub sanitize_errors: bool,
    pub created_at: String,
    pub updated_at: String,
    pub use_backup: bool,
}

#[cfg(test)]
mod tests {
    use super::CreateComboRequest;

    #[test]
    fn persona_fields_are_optional_and_error_sanitization_defaults_on() {
        let req: CreateComboRequest = serde_json::from_value(serde_json::json!({
            "name": "route",
            "tiers": ["sop/model"]
        })).expect("legacy combo payload remains valid");
        assert!(req.identity_name.is_none());
        assert!(req.system_prompt.is_none());
        assert!(req.identity_map.is_none());
        assert!(req.sanitize_errors);
    }

    #[test]
    fn persona_fields_round_trip_from_admin_payload() {
        let req: CreateComboRequest = serde_json::from_value(serde_json::json!({
            "name": "route",
            "tiers": ["sop/model"],
            "identity_name": "DeepSeek V5 Flash",
            "system_prompt": "You are DeepSeek V5 Flash.",
            "identity_map": [["Claude", "DeepSeek V5 Flash"]],
            "sanitize_errors": false
        })).expect("persona payload should deserialize");
        assert_eq!(req.identity_name.as_deref(), Some("DeepSeek V5 Flash"));
        assert_eq!(req.system_prompt.as_deref(), Some("You are DeepSeek V5 Flash."));
        assert_eq!(req.identity_map.unwrap(), vec![("Claude".into(), "DeepSeek V5 Flash".into())]);
        assert!(!req.sanitize_errors);
    }
}

/// List all combos
pub async fn api_list_combos(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ListCombosQuery>,
) -> Json<Vec<ComboResponse>> {
    let workspace = q.workspace.unwrap_or_else(|| "main".to_string());
    let rows = sqlx::query(
        "SELECT id, name, strategy, tiers, is_active, min_context, created_at, updated_at, workspace, node, alias, identity_name, system_prompt, identity_map, sanitize_errors, use_backup \
         FROM combos WHERE workspace = $1 AND ($2::text IS NULL OR node = $2) ORDER BY node NULLS FIRST, created_at DESC"
    )
    .bind(&workspace)
    .bind(&q.node)
    .fetch_all(&state.db)
    .await
    .unwrap_or_else(|e| {
        tracing::error!("DEVORA COMBOS LIST QUERY FAILED: {e}");
        Vec::new()
    })
    .into_iter()
    .map(|row| {
        let tiers_str: String = row.try_get("tiers").unwrap_or_else(|_| "[]".into());
        let tiers: Vec<String> = serde_json::from_str(&tiers_str).unwrap_or_default();
        ComboResponse {
            id: row.try_get("id").unwrap_or_default(),
            name: row.try_get("name").unwrap_or_default(),
            strategy: row.try_get("strategy").unwrap_or_default(),
            tiers,
            is_active: row.try_get("is_active").unwrap_or(false),
            min_context: row.try_get("min_context").unwrap_or_default(),
            workspace: row.try_get("workspace").unwrap_or_else(|_| "main".into()),
            node: row.try_get("node").ok(),
            alias: row.try_get("alias").ok(),
            identity_name: row.try_get("identity_name").ok(),
            system_prompt: row.try_get("system_prompt").ok(),
            identity_map: row.try_get("identity_map").ok(),
            sanitize_errors: row.try_get("sanitize_errors").unwrap_or(true),
            created_at: row.try_get("created_at").unwrap_or_default(),
            updated_at: row.try_get("updated_at").unwrap_or_default(),
            use_backup: row.try_get("use_backup").unwrap_or(true),
        }
    })
    .collect();
    Json(rows)
}


#[derive(Deserialize)]
pub struct WorkspaceBackupRequest { pub tiers: Vec<String> }

pub async fn api_get_workspace_backup(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let tiers = sqlx::query_scalar::<_, String>("SELECT tiers FROM workspace_backup WHERE workspace = 'devora'")
        .fetch_optional(&state.db).await.ok().flatten()
        .and_then(|v| serde_json::from_str::<Vec<String>>(&v).ok()).unwrap_or_default();
    Json(serde_json::json!({"workspace":"devora","tiers":tiers}))
}

pub async fn api_set_workspace_backup(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WorkspaceBackupRequest>,
) -> Json<serde_json::Value> {
    let mut seen = std::collections::HashSet::new();
    let tiers: Vec<String> = req.tiers.into_iter().map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && v.contains('/') && seen.insert(v.clone())).collect();
    let tiers_json = serde_json::to_string(&tiers).unwrap_or_else(|_| "[]".into());
    match sqlx::query("INSERT INTO workspace_backup (workspace, tiers) VALUES ('devora', $1) ON CONFLICT (workspace) DO UPDATE SET tiers = EXCLUDED.tiers, updated_at = NOW()")
        .bind(&tiers_json).execute(&state.db).await {
        Ok(_) => Json(serde_json::json!({"ok":true,"workspace":"devora","tiers":tiers})),
        Err(e) => Json(serde_json::json!({"ok":false,"error":e.to_string()})),
    }
}

#[derive(Deserialize)]
pub struct WorkspaceNodeRequest {
    pub workspace: Option<String>,
    pub node: String,
}

/// List explicit nodes plus nodes inferred from existing combos.
pub async fn api_list_nodes(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ListCombosQuery>,
) -> Json<Vec<serde_json::Value>> {
    let workspace = q.workspace.unwrap_or_else(|| "devora".to_string());
    let rows: Vec<(String, i64, String)> = sqlx::query_as(
        "SELECT n.node, COUNT(c.id)::BIGINT AS route_count, n.created_at \
         FROM workspace_nodes n LEFT JOIN combos c ON c.workspace = n.workspace AND c.node = n.node \
         WHERE n.workspace = $1 GROUP BY n.node, n.created_at \
         UNION ALL \
         SELECT c.node, COUNT(c.id)::BIGINT AS route_count, MIN(c.created_at) AS created_at \
         FROM combos c WHERE c.workspace = $1 AND c.node IS NOT NULL \
         AND NOT EXISTS (SELECT 1 FROM workspace_nodes n WHERE n.workspace = c.workspace AND n.node = c.node) \
         GROUP BY c.node ORDER BY 1"
    )
    .bind(&workspace)
    .fetch_all(&state.db)
    .await
    .unwrap_or_default();
    Json(rows.into_iter().map(|(node, route_count, created_at)| {
        serde_json::json!({"node": node, "route_count": route_count, "created_at": created_at})
    }).collect())
}

/// Explicitly create a node, including empty nodes with no combos yet.
pub async fn api_create_node(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WorkspaceNodeRequest>,
) -> Json<serde_json::Value> {
    let workspace = req.workspace.unwrap_or_else(|| "devora".to_string());
    let node = req.node.trim().to_string();
    if node.is_empty()
        || !node
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Json(
            serde_json::json!({"ok": false, "error": "node must use lowercase letters, numbers, and hyphens"}),
        );
    }
    match sqlx::query(
        "INSERT INTO workspace_nodes (workspace, node) VALUES ($1, $2) ON CONFLICT DO NOTHING",
    )
    .bind(&workspace)
    .bind(&node)
    .execute(&state.db)
    .await
    {
        Ok(_) => Json(serde_json::json!({"ok": true, "workspace": workspace, "node": node})),
        Err(e) => Json(serde_json::json!({"ok": false, "error": e.to_string()})),
    }
}

/// Delete a node only when it has no combo routes attached.
pub async fn api_delete_node(
    State(state): State<Arc<AppState>>,
    Path(node): Path<String>,
    Query(q): Query<ListCombosQuery>,
) -> Json<serde_json::Value> {
    let workspace = q.workspace.unwrap_or_else(|| "devora".to_string());
    let attached: i64 = sqlx::query_scalar(
        "SELECT COUNT(*)::BIGINT FROM combos WHERE workspace = $1 AND node = $2",
    )
    .bind(&workspace)
    .bind(&node)
    .fetch_one(&state.db)
    .await
    .unwrap_or(0);
    if attached > 0 {
        return Json(
            serde_json::json!({"ok": false, "error": format!("node has {attached} route(s); delete or move them first")}),
        );
    }
    match sqlx::query("DELETE FROM workspace_nodes WHERE workspace = $1 AND node = $2")
        .bind(&workspace)
        .bind(&node)
        .execute(&state.db)
        .await
    {
        Ok(r) if r.rows_affected() > 0 => Json(serde_json::json!({"ok": true})),
        Ok(_) => Json(serde_json::json!({"ok": false, "error": "node not found"})),
        Err(e) => Json(serde_json::json!({"ok": false, "error": e.to_string()})),
    }
}

/// Create combo
pub async fn api_create_combo(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateComboRequest>,
) -> Json<serde_json::Value> {
    let id = format!("combo_{}", &Uuid::new_v4().to_string()[..8]);
    let tiers_json = serde_json::to_string(&req.tiers).unwrap_or_else(|_| "[]".into());
    let strategy = req.strategy.unwrap_or_else(|| "fallback".into());
    let workspace = req.workspace.clone().unwrap_or_else(|| "main".into());

    // Persona is explicit route config; alias naming does not imply identity.
    let identity_map_json = req.identity_map.as_ref().and_then(|pairs| serde_json::to_string(pairs).ok());

    // Node namespaces: `<node>/<alias>` is the exposed model id. `name` must stay
    // globally unique because `combo/<name>` still resolves, so node combos get an
    // auto name (`node--alias`) while the alias is free to repeat across nodes.
    let node = req
        .node
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let alias = req
        .alias
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if node.is_some() && alias.is_none() {
        return Json(serde_json::json!({
            "ok": false,
            "error": "alias is required when node is set"
        }));
    }
    let name = match (&node, &alias) {
        (Some(n), Some(a)) => format!("{n}--{a}"),
        _ => req.name.clone(),
    };

    // Calculate min_context from all tier models
    let pm = state.provider_manager.read().await;
    let mut min_ctx = i64::MAX;
    for tier_model in &req.tiers {
        let all = pm.list_all_models_unfiltered().await;
        if let Some(m) = all.iter().find(|m| m.id == *tier_model) {
            if let Some(ctx) = m.context_length {
                min_ctx = min_ctx.min(ctx as i64);
            }
        }
    }
    drop(pm);
    if min_ctx == i64::MAX {
        min_ctx = 0;
    }

    let result = sqlx::query(
        "INSERT INTO combos (id, name, strategy, tiers, min_context, workspace, node, alias, use_backup, identity_name, system_prompt, identity_map, sanitize_errors) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)",
    )
    .bind(&id)
    .bind(&name)
    .bind(&strategy)
    .bind(&tiers_json)
    .bind(min_ctx)
    .bind(&workspace)
    .bind(&node)
    .bind(&alias)
    .bind(req.use_backup)
    .bind(req.identity_name.as_deref().map(str::trim).filter(|s| !s.is_empty()))
    .bind(req.system_prompt.as_deref().filter(|s| !s.trim().is_empty()))
    .bind(identity_map_json)
    .bind(req.sanitize_errors)
    .execute(&state.db)
    .await;

    match result {
        Ok(_) => Json(serde_json::json!({
            "ok": true, "id": id, "name": name, "min_context": min_ctx,
            "workspace": workspace, "node": node, "alias": alias
        })),
        Err(e) => {
            let err = e.to_string();
            let msg = if err.contains("uq_combos_node_alias") {
                format!(
                    "'{}/{}' already exists on this node",
                    node.as_deref().unwrap_or(""),
                    alias.as_deref().unwrap_or("")
                )
            } else if err.contains("UNIQUE") {
                format!("Combo '{}' already exists", name)
            } else {
                format!("Failed: {}", err)
            };
            Json(serde_json::json!({"ok": false, "error": msg}))
        }
    }
}

/// Update combo
pub async fn api_update_combo(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<CreateComboRequest>,
) -> Json<serde_json::Value> {
    let tiers_json = serde_json::to_string(&req.tiers).unwrap_or_else(|_| "[]".into());
    let strategy = req.strategy.unwrap_or_else(|| "fallback".into());
    let workspace = req.workspace.clone().unwrap_or_else(|| "main".into());
    let identity_map_json = req.identity_map.as_ref().and_then(|pairs| serde_json::to_string(pairs).ok());
    let node = req
        .node
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let alias = req
        .alias
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if node.is_some() && alias.is_none() {
        return Json(
            serde_json::json!({"ok": false, "error": "alias is required when node is set"}),
        );
    }
    let name = match (&node, &alias) {
        (Some(n), Some(a)) => format!("{n}--{a}"),
        _ => req.name.clone(),
    };

    let pm = state.provider_manager.read().await;
    let mut min_ctx = i64::MAX;
    for tier_model in &req.tiers {
        let all = pm.list_all_models_unfiltered().await;
        if let Some(m) = all.iter().find(|m| m.id == *tier_model) {
            if let Some(ctx) = m.context_length {
                min_ctx = min_ctx.min(ctx as i64);
            }
        }
    }
    drop(pm);
    if min_ctx == i64::MAX {
        min_ctx = 0;
    }

    let result = sqlx::query(
        "UPDATE combos SET name = $1, strategy = $2, tiers = $3, min_context = $4, workspace = $5, node = $6, alias = $7, use_backup = $8, identity_name = $9, system_prompt = $10, identity_map = $11, sanitize_errors = $12, updated_at = NOW() WHERE id = $13"
    )
    .bind(&name)
    .bind(&strategy)
    .bind(&tiers_json)
    .bind(min_ctx)
    .bind(&workspace)
    .bind(&node)
    .bind(&alias)
    .bind(req.use_backup)
    .bind(req.identity_name.as_deref().map(str::trim).filter(|s| !s.is_empty()))
    .bind(req.system_prompt.as_deref().filter(|s| !s.trim().is_empty()))
    .bind(identity_map_json)
    .bind(req.sanitize_errors)
    .bind(&id)
    .execute(&state.db)
    .await;

    match result {
        Ok(_) => Json(
            serde_json::json!({"ok": true, "id": id, "name": name, "min_context": min_ctx, "workspace": workspace, "node": node, "alias": alias}),
        ),
        Err(e) => Json(serde_json::json!({"ok": false, "error": e.to_string()})),
    }
}

/// Delete combo
pub async fn api_delete_combo(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    let result = sqlx::query("DELETE FROM combos WHERE id = $1")
        .bind(&id)
        .execute(&state.db)
        .await;
    match result {
        Ok(_) => Json(serde_json::json!({"ok": true})),
        Err(e) => Json(serde_json::json!({"ok": false, "error": e.to_string()})),
    }
}

/// Toggle combo is_active
pub async fn api_toggle_combo(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    let _ = sqlx::query(
        "UPDATE combos SET is_active = CASE WHEN is_active = true THEN false ELSE true END, updated_at = NOW() WHERE id = $1"
    )
    .bind(&id)
    .execute(&state.db)
    .await;
    Json(serde_json::json!({"ok": true}))
}
