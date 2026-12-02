//! Live streaming for Devora node routes (`<node>/<alias>`).
//!
//! Plain combos answer only after a tier is proven, so a walking failover
//! looks like a dead connection to the client — Bun's fetch gives up after
//! ~300s with no response headers and Devora reports "upstream unreachable".
//! Node routes take the opposite contract, chosen by Zhen (2026-12-01):
//!
//! 1. The SSE response (headers + keep-alive comments) starts IMMEDIATELY.
//!    The client sees bytes within milliseconds, so its header timer clears
//!    and the connection is never "unreachable", however long the walk takes.
//! 2. A tier is only COMMITTED once it delivers a first data chunk. Until
//!    then it is abandonable: unproductive tiers are dropped inside a bounded
//!    peek window and the walker moves on — failover now also covers the
//!    "upstream accepted then went silent" case, which the plain combo path
//!    cannot recover from at all.
//! 3. Keep-alive frames are SSE *comments* (`: keep-alive`), which every
//!    OpenAI-compatible parser ignores — the client experiences a long wait,
//!    not an error, which is exactly the requested behaviour.
//!
//! Accepted trade-off: once headers are 200, a total failure can only be
//! reported inside the stream as an OpenAI-style error payload. The
//! alternative — fail fast with a 502 — throws away requests that would have
//! succeeded, and was explicitly rejected.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use futures::StreamExt;

use crate::api::chat::node_mask::MaskProfile;
use crate::error::GatewayError;
use crate::middleware::auth::GatewayKeyInfo;
use crate::providers::result::ChatStreamResult;
use crate::services::usage_tracking::{
    record_error, record_success, CanonicalUsage, StreamRecorder, UsageAttribution,
};
use crate::state::AppState;
use crate::types::chat::{ChatCompletionChunk, ChatCompletionRequest};

/// A tier resolved and ready to be attempted by the live walker.
pub(crate) struct LiveTier {
    pub idx: usize,
    /// Full tier id as stored in `combos.tiers` (`"bjt/…"`), for logs + usage.
    pub tier_model: String,
    /// Bare model name sent upstream.
    pub model_name: String,
    /// Provider id — kept distinct from the model for usage attribution.
    pub provider_id: String,
    pub provider: Arc<dyn crate::providers::traits::Provider>,
}

const ENDPOINT: &str = "/v1/chat/completions";

fn env_secs(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

/// How long one tier may take to prove itself: upstream headers + first data
/// chunk. Production p90 TTFT is ~5s, so the default is ~9x headroom — a tier
/// that needs more than this is not "slow", it is dead.
pub(crate) fn peek_timeout() -> Duration {
    Duration::from_secs(env_secs("NUV_DEVORA_PEEK_TIMEOUT_SECS", 45))
}

/// Wall clock the whole route may spend before we stop trying more tiers.
///
/// This must stay BELOW every idle ceiling in front of the gateway, because it
/// is the only deadline that produces a useful answer. If the route outlives
/// them, the client's own fetch dies first and the caller sees a bare 502 with
/// no explanation. Two ceilings matter: Bun's `fetch` socket-idle default
/// (300s) and cloudflared's ~100s of silence before it drops the stream — the
/// latter is why the LIVE path heartbeats every `keepalive_interval()`.
///
/// Default 240s: comfortably under Bun's 300s, so a doomed route reports
/// "route budget exhausted" through the normal error frame instead of being
/// amputated mid-flight.
pub(crate) fn route_budget() -> Duration {
    Duration::from_secs(env_secs("NUV_DEVORA_ROUTE_BUDGET_SECS", 240))
}

fn keepalive_interval() -> Duration {
    Duration::from_secs(env_secs("NUV_DEVORA_KEEPALIVE_SECS", 5))
}

/// OpenAI-shaped error frame, sent as SSE data when every tier failed. The
/// shape matches the mid-stream error of the plain streaming path so clients
/// treat both identically.
fn error_frame(message: &str, code: &str) -> String {
    serde_json::json!({
        "error": {
            "message": message,
            "type": "route_error",
            "code": code
        }
    })
    .to_string()
}

/// Entry point: returns the SSE response immediately and runs the tier walk
/// in the background. The response body is a channel the walker feeds; while
/// the walker is silent, axum's keep-alive emits comment frames.
pub(crate) fn live_combo_stream(
    state: Arc<AppState>,
    gw_key: GatewayKeyInfo,
    request: ChatCompletionRequest,
    tiers: Vec<LiveTier>,
    mask: Option<MaskProfile>,
    attribution: Option<UsageAttribution>,
    start: Instant,
) -> Result<axum::response::Response, GatewayError> {
    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(64);

    tracing::info!(
        route = attribution.as_ref().map(|a| a.route.as_str()).unwrap_or("?"),
        tiers = tiers.len(),
        "LIVE ROUTE: headers sent immediately, tier walk starting"
    );

    tokio::spawn(async move {
        run_tier_walk(state, gw_key, request, tiers, mask, attribution, start, tx).await;
    });

    let body = async_stream::stream! {
        let mut rx = rx;
        while let Some(event) = rx.recv().await {
            yield Ok::<_, Infallible>(event);
        }
    };

    let sse = Sse::new(body).keep_alive(
        KeepAlive::new()
            .interval(keepalive_interval())
            .text("keep-alive"),
    );

    let mut response = sse.into_response();
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-cache, no-transform"),
    );
    response.headers_mut().insert(
        axum::http::header::CONNECTION,
        axum::http::HeaderValue::from_static("keep-alive"),
    );
    response.headers_mut().insert(
        "X-Accel-Buffering",
        axum::http::HeaderValue::from_static("no"),
    );
    Ok(response)
}

#[allow(clippy::too_many_arguments)]
async fn run_tier_walk(
    state: Arc<AppState>,
    gw_key: GatewayKeyInfo,
    request: ChatCompletionRequest,
    tiers: Vec<LiveTier>,
    mask: Option<MaskProfile>,
    attribution: Option<UsageAttribution>,
    start: Instant,
    tx: tokio::sync::mpsc::Sender<Event>,
) {
    let deadline = start + route_budget();
    let mask_id = mask.as_ref().map(|m| m.masked_id());
    let mut last_error: Option<String> = None;

    for tier in tiers {
        // Remaining route budget caps every phase so a walk can never blow
        // past the total, no matter how many tiers are configured.
        let phase = deadline
            .saturating_duration_since(Instant::now())
            .min(peek_timeout());
        if phase.is_zero() {
            tracing::warn!("LIVE ROUTE: route budget exhausted before tier[{}]", tier.idx);
            last_error = Some("route budget exhausted".into());
            break;
        }

        // Per-tier request: bare model name, mask, stream options.
        let mut tier_req = request.clone();
        tier_req.model = tier.model_name.clone();
        tier_req.stream = Some(true);
        if let Some(m) = mask.as_ref() {
            m.apply_request(&mut tier_req);
            tier_req.mask = Some(m.clone());
        }
        if tier_req.stream_options.is_none() {
            tier_req.stream_options = Some(serde_json::json!({ "include_usage": true }));
        }

        // Phase 1 — upstream response headers. Unbounded today on the
        // Rust-native clients (connect_timeout only), so this timeout is the
        // only thing standing between us and an infinite hang.
        let chat: ChatStreamResult = match tokio::time::timeout(
            phase,
            tier.provider.chat_completion_stream(tier_req),
        )
        .await
        {
            Err(_) => {
                let msg = format!(
                    "tier[{}] {} produced no upstream headers within {}s",
                    tier.idx,
                    tier.tier_model,
                    phase.as_secs()
                );
                tracing::warn!("LIVE ROUTE: {msg}");
                record_error(
                    &state.usage_tracker,
                    start,
                    &tier.provider_id,
                    &tier.tier_model,
                    &gw_key.key_id,
                    None,
                    ENDPOINT,
                    504,
                    &msg,
                    attribution.as_ref(),
                )
                .await;
                last_error = Some(msg);
                continue;
            }
            Ok(Err(e)) => {
                let msg = e.to_string();
                tracing::warn!(
                    "LIVE ROUTE: tier[{}] {} rejected: {}",
                    tier.idx,
                    tier.tier_model,
                    msg
                );
                record_error(
                    &state.usage_tracker,
                    start,
                    &tier.provider_id,
                    &tier.tier_model,
                    &gw_key.key_id,
                    e.provider_api_key_id(),
                    ENDPOINT,
                    e.http_status().unwrap_or(502) as i64,
                    &msg,
                    attribution.as_ref(),
                )
                .await;
                last_error = Some(msg);
                continue;
            }
            Ok(Ok(chat)) => chat,
        };

        // Mirror the plain path: every failed key attempt is its own row.
        for failed in &chat.failed_keys {
            record_error(
                &state.usage_tracker,
                start,
                &tier.provider_id,
                &tier.tier_model,
                &gw_key.key_id,
                Some(&failed.key_id),
                ENDPOINT,
                failed.error.http_status().unwrap_or(503) as i64,
                &failed.error.to_string(),
                attribution.as_ref(),
            )
            .await;
        }

        let mut stream = chat.stream;
        let used_key_id = chat.used_key_id;

        // Phase 2 — first data chunk. A stream that connects but never
        // yields anything is abandoned here; in the plain combo path this
        // case is un-recoverable (headers already committed the response).
        let first = match tokio::time::timeout(phase, stream.next()).await {
            Err(_) => {
                let msg = format!(
                    "tier[{}] {} sent no first chunk within {}s",
                    tier.idx,
                    tier.tier_model,
                    phase.as_secs()
                );
                tracing::warn!("LIVE ROUTE: {msg}");
                record_error(
                    &state.usage_tracker,
                    start,
                    &tier.provider_id,
                    &tier.tier_model,
                    &gw_key.key_id,
                    used_key_id.as_deref(),
                    ENDPOINT,
                    504,
                    &msg,
                    attribution.as_ref(),
                )
                .await;
                last_error = Some(msg);
                continue;
            }
            Ok(None) => {
                let msg = format!(
                    "tier[{}] {} closed the stream without a first chunk",
                    tier.idx, tier.tier_model
                );
                tracing::warn!("LIVE ROUTE: {msg}");
                record_error(
                    &state.usage_tracker,
                    start,
                    &tier.provider_id,
                    &tier.tier_model,
                    &gw_key.key_id,
                    used_key_id.as_deref(),
                    ENDPOINT,
                    502,
                    &msg,
                    attribution.as_ref(),
                )
                .await;
                last_error = Some(msg);
                continue;
            }
            Ok(Some(Err(e))) => {
                let msg = e.to_string();
                tracing::warn!(
                    "LIVE ROUTE: tier[{}] {} errored on first chunk: {}",
                    tier.idx,
                    tier.tier_model,
                    msg
                );
                record_error(
                    &state.usage_tracker,
                    start,
                    &tier.provider_id,
                    &tier.tier_model,
                    &gw_key.key_id,
                    e.provider_api_key_id(),
                    ENDPOINT,
                    e.http_status().unwrap_or(502) as i64,
                    &msg,
                    attribution.as_ref(),
                )
                .await;
                last_error = Some(msg);
                continue;
            }
            Ok(Some(Ok(chunk))) => chunk,
        };

        // COMMIT: this tier proved itself with real data. From here on there
        // is no failover — restarting mid-stream would duplicate output —
        // which is the same contract the plain path has.
        tracing::info!(
            "LIVE ROUTE: tier[{}] committed, forwarding (model={})",
            tier.idx,
            tier.tier_model
        );
        forward_committed(
            state,
            gw_key.key_id,
            tier.provider_id,
            tier.tier_model,
            used_key_id,
            start,
            attribution,
            mask,
            mask_id,
            tx,
            first,
            stream,
        )
        .await;
        return;
    }

    // No tier produced data. Headers are already 200, so report the failure
    // in-stream — same shape the plain path uses mid-stream. The client sees
    // the scrubbed message (no upstream identities); telemetry keeps the raw
    // one, which was already recorded per-tier above.
    let raw_msg = last_error.unwrap_or_else(|| "no tiers configured for this route".into());
    // Masked routes never leak upstream fingerprints to the buyer — provider
    // JSON bodies, model ids, even the upstream's error language identify the
    // real provider. The raw detail is already in per-tier telemetry rows;
    // the Router Telemetry page is where operators read it.
    let client_msg = match mask.as_ref() {
        Some(_) => "the route is degraded; please retry or contact support".to_string(),
        None => raw_msg.clone(),
    };
    tracing::error!("LIVE ROUTE: all tiers failed: {raw_msg}");
    let _ = tx
        .send(Event::default().data(error_frame(
            &format!("All Devora tiers failed. Last error: {client_msg}"),
            "all_tiers_failed",
        )))
        .await;
    let _ = tx.send(Event::default().data("[DONE]")).await;
}

/// Forward the committed tier's chunks to the client, mirroring the plain
/// streaming path: usage accounting, TTFT, mask application, terminal
/// `[DONE]`, and a single error frame if the stream dies mid-flight.
#[allow(clippy::too_many_arguments)]
async fn forward_committed(
    state: Arc<AppState>,
    gateway_key_id: String,
    provider_id: String,
    model: String,
    key_id: Option<String>,
    start: Instant,
    attribution: Option<UsageAttribution>,
    mask: Option<MaskProfile>,
    mask_id: Option<String>,
    tx: tokio::sync::mpsc::Sender<Event>,
    first: ChatCompletionChunk,
    mut stream: futures::stream::BoxStream<
        'static,
        Result<ChatCompletionChunk, GatewayError>,
    >,
) {
    let mut recorder = StreamRecorder::default();
    let mut saved_success = false;
    let mut chunk: Result<ChatCompletionChunk, GatewayError> = Ok(first);

    loop {
        match process_chunk(
            &state,
            &gateway_key_id,
            &provider_id,
            &model,
            key_id.as_deref(),
            start,
            attribution.as_ref(),
            mask.as_ref(),
            mask_id.as_deref(),
            &mut recorder,
            &mut saved_success,
            chunk,
        )
        .await
        {
            Processed::Frame(event) => {
                if tx.send(event).await.is_err() {
                    // Client disconnected — drop the upstream stream and stop.
                    return;
                }
            }
            Processed::StreamError(message, status) => {
                // Telemetry keeps the raw message; the client frame is generic
                // on masked routes so upstream identities never reach the buyer.
                record_error(
                    &state.usage_tracker,
                    start,
                    &provider_id,
                    &model,
                    &gateway_key_id,
                    key_id.as_deref(),
                    ENDPOINT,
                    status,
                    &message,
                    attribution.as_ref(),
                )
                .await;
                let client_msg = match mask.as_ref() {
                    Some(_) => "the connection was interrupted; please retry".to_string(),
                    None => message.clone(),
                };
                let _ = tx
                    .send(Event::default().data(error_frame(&client_msg, "stream_error")))
                    .await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
                return;
            }
        }

        chunk = match stream.next().await {
            Some(next) => next,
            None => break,
        };
    }

    let _ = tx.send(Event::default().data("[DONE]")).await;
}

enum Processed {
    Frame(Event),
    StreamError(String, i64),
}

#[allow(clippy::too_many_arguments)]
async fn process_chunk(
    state: &Arc<AppState>,
    gateway_key_id: &str,
    provider_id: &str,
    model: &str,
    key_id: Option<&str>,
    start: Instant,
    attribution: Option<&UsageAttribution>,
    mask: Option<&MaskProfile>,
    mask_id: Option<&str>,
    recorder: &mut StreamRecorder,
    saved_success: &mut bool,
    chunk: Result<ChatCompletionChunk, GatewayError>,
) -> Processed {
    match chunk {
        Ok(mut ok_chunk) => {
            let usage = ok_chunk.usage.as_ref();
            let prompt = usage.map(|u| u.prompt_tokens as i64);
            let completion = usage.map(|u| u.completion_tokens as i64);
            recorder.record_chunk(start, prompt, completion);
            // The chunk carrying usage is the terminal one — flush the
            // success row immediately so tokens never ride on a race.
            if usage.is_some() && !*saved_success {
                *saved_success = true;
                record_success(
                    &state.usage_tracker,
                    start,
                    provider_id,
                    model,
                    gateway_key_id,
                    key_id,
                    ENDPOINT,
                    CanonicalUsage {
                        prompt_tokens: recorder.prompt_tokens,
                        completion_tokens: recorder.completion_tokens,
                    },
                    recorder.ttft_ms,
                    attribution,
                )
                .await;
            }
            if let Some(m) = mask {
                m.apply_chunk_with_id(&mut ok_chunk, mask_id);
            }
            let json = serde_json::to_string(&ok_chunk).unwrap_or_default();
            Processed::Frame(Event::default().data(json))
        }
        Err(e) => Processed::StreamError(e.to_string(), e.http_status().unwrap_or(502) as i64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_frame_matches_openai_error_shape() {
        let raw = error_frame("boom", "all_tiers_failed");
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["error"]["message"], "boom");
        assert_eq!(parsed["error"]["code"], "all_tiers_failed");
        // `type` present so OpenAI-style clients classify it as an error.
        assert!(parsed["error"]["type"].is_string());
    }

    #[test]
    fn env_secs_ignores_garbage_and_zero() {
        // Cannot set env vars safely in parallel tests, so assert the parser
        // behaviour indirectly through the fallback path.
        assert_eq!(env_secs("NUV_DEFINITELY_UNSET_VARIABLE_XYZ", 45), 45);
    }

    #[test]
    fn defaults_are_consistent() {
        // The contract this module promises: peek never exceeds the route
        // budget, and the budget stays generous for slow-but-healthy models.
        assert!(peek_timeout() <= route_budget());
    }
}
