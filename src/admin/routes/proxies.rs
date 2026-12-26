//! Outbound proxy registry.
//!
//! `scheme` is the protocol spoken *to the proxy*:
//! - `http`   — plain HTTP CONNECT
//! - `https`  — TLS to the proxy itself (e.g. URnetwork hosted proxies)
//! - `socks5` — SOCKS5 (username/password optional)
//!
//! `POST /:id/test` dials the proxy for real (8s budget) and records latency
//! plus success/failure counters. Nothing here routes provider traffic yet —
//! this is the registry the gateway will pick proxies from.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::state::AppState;

type ApiError = (StatusCode, Json<serde_json::Value>);

const SELECT_COLS: &str =
    "id, scheme, host, port, COALESCE(username, ''), COALESCE(password, ''), \
     label, COALESCE(country, ''), COALESCE(city, ''), \
     is_active, latency_ms, success_count, fail_count, used_by, last_checked_at, created_at";

type ProxyRow = (
    String,         // id
    String,         // scheme
    String,         // host
    i64,            // port
    String,         // username
    String,         // password
    Option<String>, // label
    String,         // country
    String,         // city
    bool,           // is_active
    Option<i64>,    // latency_ms
    i64,            // success_count
    i64,            // fail_count
    i64,            // used_by
    Option<String>, // last_checked_at
    String,         // created_at
);

#[derive(Serialize)]
pub struct ProxyResponse {
    pub id: String,
    pub scheme: String,
    pub host: String,
    pub port: i64,
    pub username: String,
    pub password: String,
    pub label: Option<String>,
    pub country: String,
    pub city: String,
    pub is_active: bool,
    pub latency_ms: Option<i64>,
    pub success_rate: f64,
    pub used_by: i64,
    pub last_checked_at: Option<String>,
    pub created_at: String,
}

fn to_response(row: ProxyRow) -> ProxyResponse {
    let (
        id,
        scheme,
        host,
        port,
        username,
        password,
        label,
        country,
        city,
        is_active,
        latency_ms,
        success_count,
        fail_count,
        used_by,
        last_checked_at,
        created_at,
    ) = row;

    let total = success_count + fail_count;
    let success_rate = if total == 0 {
        0.0
    } else {
        ((success_count as f64 / total as f64) * 1000.0).round() / 10.0
    };

    ProxyResponse {
        id,
        scheme,
        host,
        port,
        username,
        password,
        label,
        country,
        city,
        is_active,
        latency_ms,
        success_rate,
        used_by,
        last_checked_at,
        created_at,
    }
}

fn err(status: StatusCode, message: impl Into<String>) -> ApiError {
    (status, Json(json!({ "message": message.into() })))
}

fn now_iso() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

async fn fetch_one(db: &sqlx::PgPool, id: &str) -> Option<ProxyResponse> {
    let q = format!("SELECT {SELECT_COLS} FROM proxies WHERE id = $1");
    sqlx::query_as::<_, ProxyRow>(&q)
        .bind(id)
        .fetch_optional(db)
        .await
        .ok()
        .flatten()
        .map(to_response)
}

/* ------------------------------------------------------------------ */
/* list                                                               */
/* ------------------------------------------------------------------ */

pub async fn api_list_proxies(State(state): State<Arc<AppState>>) -> Json<Vec<ProxyResponse>> {
    let q =
        format!("SELECT {SELECT_COLS} FROM proxies ORDER BY is_active DESC, scheme, host, port");
    let rows = sqlx::query_as::<_, ProxyRow>(&q)
        .fetch_all(&state.db)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(to_response)
        .collect();
    Json(rows)
}

/* ------------------------------------------------------------------ */
/* bulk import                                                        */
/* ------------------------------------------------------------------ */

#[derive(Deserialize)]
pub struct ProxyInput {
    #[serde(default)]
    pub scheme: Option<String>,
    pub host: String,
    pub port: i64,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Deserialize)]
pub struct BulkImportRequest {
    pub items: Vec<ProxyInput>,
}

#[derive(Serialize)]
pub struct BulkImportResponse {
    pub added: usize,
    pub skipped: usize,
}

impl ProxyInput {
    /// Returns the normalised insert tuple, or a reason the row is unusable.
    fn normalise(&self) -> Result<(String, String, i64, String, String, Option<String>), String> {
        let scheme = self
            .scheme
            .as_deref()
            .unwrap_or("http")
            .trim()
            .to_ascii_lowercase();
        if !matches!(scheme.as_str(), "http" | "https" | "socks5" | "socks5h") {
            return Err(format!("unsupported scheme '{scheme}'"));
        }

        let host = self.host.trim().to_ascii_lowercase();
        if host.is_empty() || host.len() > 253 {
            return Err("bad host".into());
        }
        if !host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        {
            return Err("bad host".into());
        }

        if !(1..=65535).contains(&self.port) {
            return Err("bad port".into());
        }

        let username = self.username.clone().unwrap_or_default();
        let password = self.password.clone().unwrap_or_default();
        if username.len() > 512 || password.len() > 512 {
            return Err("credentials too long".into());
        }

        Ok((
            scheme,
            host,
            self.port,
            username,
            password,
            self.label.clone(),
        ))
    }
}

pub async fn api_bulk_import(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BulkImportRequest>,
) -> Result<Json<BulkImportResponse>, ApiError> {
    if req.items.is_empty() {
        return Ok(Json(BulkImportResponse {
            added: 0,
            skipped: 0,
        }));
    }
    if req.items.len() > 5000 {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "too many proxies in one import (max 5000)",
        ));
    }

    let mut added = 0usize;
    let mut skipped = 0usize;
    let created = now_iso();

    for item in &req.items {
        let (scheme, host, port, username, password, label) = match item.normalise() {
            Ok(t) => t,
            Err(reason) => {
                tracing::warn!(host = %item.host, port = item.port, %reason, "proxy import rejected");
                skipped += 1;
                continue;
            }
        };

        let id = format!("px_{}", uuid::Uuid::new_v4().simple());
        let res = sqlx::query(
            "INSERT INTO proxies (id, scheme, host, port, username, password, label, created_at, updated_at) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $8) \
             ON CONFLICT (host, port) DO NOTHING",
        )
        .bind(&id)
        .bind(&scheme)
        .bind(&host)
        .bind(port)
        .bind(&username)
        .bind(&password)
        .bind(&label)
        .bind(&created)
        .execute(&state.db)
        .await;

        match res {
            Ok(r) if r.rows_affected() == 1 => added += 1,
            Ok(_) => skipped += 1,
            Err(e) => {
                tracing::error!(error = %e, "proxy insert failed");
                skipped += 1;
            }
        }
    }

    Ok(Json(BulkImportResponse { added, skipped }))
}

/* ------------------------------------------------------------------ */
/* update / delete                                                    */
/* ------------------------------------------------------------------ */

#[derive(Deserialize)]
pub struct UpdateProxyRequest {
    pub is_active: Option<bool>,
    pub label: Option<String>,
}

pub async fn api_update_proxy(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<UpdateProxyRequest>,
) -> Result<Json<ProxyResponse>, ApiError> {
    let affected = sqlx::query(
        "UPDATE proxies SET \
            is_active = COALESCE($2, is_active), \
            label = COALESCE($3, label), \
            updated_at = $4 \
         WHERE id = $1",
    )
    .bind(&id)
    .bind(req.is_active)
    .bind(&req.label)
    .bind(now_iso())
    .execute(&state.db)
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "proxy update failed");
        err(StatusCode::INTERNAL_SERVER_ERROR, "update failed")
    })?
    .rows_affected();

    if affected == 0 {
        return Err(err(StatusCode::NOT_FOUND, "proxy not found"));
    }

    fetch_one(&state.db, &id)
        .await
        .map(Json)
        .ok_or_else(|| err(StatusCode::NOT_FOUND, "proxy not found"))
}

#[derive(Deserialize)]
pub struct BulkDeleteRequest {
    pub ids: Vec<String>,
}

#[derive(Serialize)]
pub struct BulkDeleteResponse {
    pub deleted: u64,
}

pub async fn api_bulk_delete(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BulkDeleteRequest>,
) -> Result<Json<BulkDeleteResponse>, ApiError> {
    if req.ids.is_empty() {
        return Ok(Json(BulkDeleteResponse { deleted: 0 }));
    }
    if req.ids.len() > 5000 {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "too many ids in one delete (max 5000)",
        ));
    }

    let deleted = sqlx::query("DELETE FROM proxies WHERE id = ANY($1)")
        .bind(&req.ids)
        .execute(&state.db)
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "bulk proxy delete failed");
            err(StatusCode::INTERNAL_SERVER_ERROR, "delete failed")
        })?
        .rows_affected();

    tracing::info!(requested = req.ids.len(), deleted, "proxies bulk deleted");
    Ok(Json(BulkDeleteResponse { deleted }))
}

pub async fn api_delete_proxy(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match sqlx::query("DELETE FROM proxies WHERE id = $1")
        .bind(&id)
        .execute(&state.db)
        .await
    {
        Ok(r) if r.rows_affected() == 1 => {
            (StatusCode::OK, Json(json!({ "success": true }))).into_response()
        }
        Ok(_) => err(StatusCode::NOT_FOUND, "proxy not found").into_response(),
        Err(e) => {
            tracing::error!(error = %e, "proxy delete failed");
            err(StatusCode::INTERNAL_SERVER_ERROR, "delete failed").into_response()
        }
    }
}

/* ------------------------------------------------------------------ */
/* real connectivity test                                             */
/* ------------------------------------------------------------------ */

const TEST_URL: &str = "https://api.ipify.org";

pub async fn api_test_proxy(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<ProxyResponse>, ApiError> {
    let row = sqlx::query_as::<_, (String, String, i64, String, String)>(
        "SELECT scheme, host, port, username, password FROM proxies WHERE id = $1",
    )
    .bind(&id)
    .fetch_optional(&state.db)
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "proxy lookup failed");
        err(StatusCode::INTERNAL_SERVER_ERROR, "lookup failed")
    })?
    .ok_or_else(|| err(StatusCode::NOT_FOUND, "proxy not found"))?;

    let (scheme, host, port, username, password) = row;
    let proxy_url = format!("{scheme}://{host}:{port}");

    // HTTPS proxies (TLS to the proxy) are supported by reqwest when the
    // scheme is https; failures fall through to the error branch below and are
    // recorded verbatim so the UI can show why a proxy is dead.
    let mut proxy = reqwest::Proxy::all(&proxy_url)
        .map_err(|e| err(StatusCode::BAD_REQUEST, format!("invalid proxy url: {e}")))?;
    if !username.is_empty() {
        proxy = proxy.basic_auth(&username, &password);
    }

    let client = reqwest::Client::builder()
        .proxy(proxy)
        .timeout(Duration::from_secs(8))
        .build()
        .map_err(|e| {
            err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("client build: {e}"),
            )
        })?;

    let started = Instant::now();
    let outcome = client.get(TEST_URL).send().await;
    let elapsed = started.elapsed();

    let checked = now_iso();
    match outcome {
        Ok(resp) if resp.status().is_success() => {
            let latency = elapsed.as_millis() as i64;
            sqlx::query(
                "UPDATE proxies SET latency_ms = $2, success_count = success_count + 1, \
                    last_checked_at = $3, last_error = NULL, updated_at = $3 WHERE id = $1",
            )
            .bind(&id)
            .bind(latency)
            .bind(&checked)
            .execute(&state.db)
            .await
            .ok();
            tracing::info!(proxy = %proxy_url, latency_ms = latency, "proxy test ok");
        }
        Ok(resp) => {
            let msg = format!("upstream responded {}", resp.status());
            record_failure(&state, &id, &msg, &checked).await;
        }
        Err(e) => {
            let msg = e.to_string();
            record_failure(&state, &id, &msg, &checked).await;
        }
    }

    fetch_one(&state.db, &id)
        .await
        .map(Json)
        .ok_or_else(|| err(StatusCode::NOT_FOUND, "proxy not found"))
}

async fn record_failure(state: &AppState, id: &str, message: &str, checked: &str) {
    tracing::warn!(proxy_id = %id, error = %message, "proxy test failed");
    sqlx::query(
        "UPDATE proxies SET fail_count = fail_count + 1, last_checked_at = $2, \
            last_error = $3, updated_at = $2 WHERE id = $1",
    )
    .bind(id)
    .bind(checked)
    .bind(message.chars().take(500).collect::<String>())
    .execute(&state.db)
    .await
    .ok();
}
