//! Client-facing proxy list — `GET /v1/proxies`.
//!
//! Same auth as the rest of `/v1/*`: a gateway key (`Authorization: Bearer …`).
//! Only *active* proxies are returned, and credentials are included because the
//! caller needs them to actually dial the proxy.
//!
//! Query params:
//!   limit  = 1..=500   (default 20)
//!   offset = >=0       (default 0)
//!   order  = created | latency | success | random   (default created)
//!   scheme = http | https | socks5 | socks5h        (optional filter)

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::routing::get;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::state::AppState;

pub fn routes(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/proxies", get(list_proxies))
        .with_state(state)
}

#[derive(Deserialize)]
pub struct ProxyQuery {
    pub limit: Option<i64>,
    pub offset: Option<i64>,
    pub order: Option<String>,
    pub scheme: Option<String>,
}

#[derive(Serialize)]
pub struct ProxyItem {
    pub id: String,
    pub scheme: String,
    pub host: String,
    pub port: i64,
    pub username: String,
    pub password: String,
    pub url: String,
    pub label: Option<String>,
    pub latency_ms: Option<i64>,
    pub success_rate: f64,
    pub created_at: String,
}

#[derive(Serialize)]
pub struct ProxyListResponse {
    pub object: &'static str,
    pub data: Vec<ProxyItem>,
    pub total: i64,
    pub limit: i64,
    pub offset: i64,
}

pub async fn list_proxies(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ProxyQuery>,
) -> Json<ProxyListResponse> {
    let limit = q.limit.unwrap_or(20).clamp(1, 500);
    let offset = q.offset.unwrap_or(0).max(0);

    // Whitelisted ORDER BY — never interpolate client input raw.
    let order = match q.order.as_deref().unwrap_or("created") {
        "latency" => "COALESCE(latency_ms, 999999) ASC, created_at ASC",
        "success" => "CASE WHEN success_count + fail_count = 0 THEN -1 \
                      ELSE success_count::float / (success_count + fail_count) END DESC, created_at ASC",
        "random" => "random()",
        _ => "created_at ASC, id ASC",
    };

    let scheme = q.scheme.as_deref().map(|s| s.to_ascii_lowercase());
    let total: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM proxies WHERE is_active = true AND ($1::text IS NULL OR scheme = $1)",
    )
    .bind(&scheme)
    .fetch_one(&state.db)
    .await
    .unwrap_or(0);

    let sql = format!(
        "SELECT id, scheme, host, port, COALESCE(username, ''), COALESCE(password, ''), \
                label, latency_ms, success_count, fail_count, created_at \
         FROM proxies WHERE is_active = true AND ($1::text IS NULL OR scheme = $1) \
         ORDER BY {order} LIMIT $2 OFFSET $3"
    );

    let rows = sqlx::query_as::<_, (String, String, String, i64, String, String, Option<String>, Option<i64>, i64, i64, String)>(&sql)
        .bind(&scheme)
        .bind(limit)
        .bind(offset)
        .fetch_all(&state.db)
        .await
        .unwrap_or_default();

    let data = rows
        .into_iter()
        .map(|(id, scheme, host, port, username, password, label, latency_ms, ok, fail, created_at)| {
            let total_calls = ok + fail;
            let success_rate = if total_calls == 0 {
                0.0
            } else {
                ((ok as f64 / total_calls as f64) * 1000.0).round() / 10.0
            };
            let url = format!("{scheme}://{host}:{port}");
            ProxyItem {
                id,
                scheme,
                host,
                port,
                username,
                password,
                url,
                label,
                latency_ms,
                success_rate,
                created_at,
            }
        })
        .collect();

    Json(ProxyListResponse {
        object: "list",
        data,
        total,
        limit,
        offset,
    })
}
