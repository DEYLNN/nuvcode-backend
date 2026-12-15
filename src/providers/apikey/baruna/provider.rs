use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use sqlx::PgPool;

use crate::db::models::ApiKey;
use crate::error::GatewayError;
use crate::providers::concurrency::{ConcurrencyGuard, ConcurrencyTracker};
use crate::providers::key_manager::KeyManager;
use crate::providers::result::{ChatResult, ChatStreamResult, FailedKeyAttempt};
use crate::providers::traits::Provider;
use crate::types::chat::ChatCompletionRequest;
use crate::types::model::Model;
use crate::types::provider::ProviderMetadata;

use super::auth::BrnaCredential;
use super::client::BrnaClient;
use super::constants;

/// Baruna Dev provider — only locks keys on 401 (dead credential).
/// All other statuses (400/402/403/404/429/5xx) leave the key available.
///
/// Baruna's 429s come from **concurrency**, not from a per-minute budget: three
/// simultaneous requests on one key are fine, a fourth gets
/// `429 {"error":{"code":"capacity_exhausted"}}`. The `NUV_BRNA_RPM` window never
/// trips on a burst that small, which is why it did not stop the 429s (and the
/// repeated hammering is what got keys banned upstream).
///
/// Two guards now sit in front of upstream:
/// 1. `ConcurrencyTracker` — at most `NUV_BRNA_CONCURRENCY` in-flight requests
///    per key. A request that finds every key saturated **waits** for a slot
///    (bounded by `NUV_BRNA_BUSY_WAIT_SECS`) instead of failing, so a burst
///    becomes a queue.
/// 2. `capacity_exhausted` retry — if upstream still answers 429, back off
///    (exponential + jitter) and retry the same key up to
///    `NUV_BRNA_429_RETRIES` times before failing over.
pub struct BrnaProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: BrnaClient,
    concurrency: ConcurrencyTracker,
}

/// True only for a dead credential. **Never** 429: a rate-limited key must stay
/// available for the next request.
fn is_key_error(status: Option<u16>) -> bool {
    matches!(status, Some(401))
}

/// Baruna's "too many in flight on this key" answer — transient, retryable on
/// the SAME key. A quota/billing 429 must not be retried this way.
fn is_capacity_exhausted(err: &GatewayError) -> bool {
    match err {
        GatewayError::ProviderHttpError { status, body, .. } if *status == 429 => {
            let b = body.to_ascii_lowercase();
            b.contains("capacity_exhausted") || b.contains("capacity exhausted")
        }
        _ => false,
    }
}

impl BrnaProvider {
    pub fn new_with_keys(keys: Vec<ApiKey>, db: Arc<PgPool>) -> Self {
        let metadata = ProviderMetadata {
            name: constants::PROVIDER_ID.to_string(),
            display_name: constants::PROVIDER_NAME.to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            capabilities: vec![
                "chat".to_string(),
                "models".to_string(),
                "streaming".to_string(),
            ],
            icon_path: String::new(),
            category: constants::CATEGORY.to_string(),
            icon_name: constants::ICON_NAME.to_string(),
            color: constants::COLOR.to_string(),
            oauth_flow: None,
            model_prefix: None,
            validate_url: constants::VALIDATE_URL.to_string(),
        };
        Self {
            metadata,
            keys: KeyManager::new_with_pool(keys, constants::PROVIDER_ID, Some((*db).clone()))
                .with_rpm(constants::brna_rpm()),
            client: BrnaClient::new(),
            concurrency: ConcurrencyTracker::new(constants::brna_concurrency()),
        }
    }

    /// How long a request may queue for a free concurrency slot.
    fn busy_wait(&self) -> Duration {
        Duration::from_secs(constants::brna_busy_wait_secs())
    }

    /// Pick a key that has BOTH a free RPM slot and a free concurrency slot,
    /// returning the guard so the slot is held for the whole request.
    ///
    /// Only the key that is actually dialled gets its RPM slot charged
    /// (`commit_pick`), so a burst that waits in the queue does not burn the
    /// minute budget of keys it never touches.
    async fn acquire_key(
        &self,
        excluded: &[String],
    ) -> Result<(ApiKey, ConcurrencyGuard), GatewayError> {
        let deadline = std::time::Instant::now() + self.busy_wait();
        let mut warned = false;
        let unlimited = self.concurrency.is_unlimited();

        loop {
            // Probe every eligible key (no RPM slot consumed here).
            for key_id in self.keys.available_key_ids(excluded) {
                // Concurrency first: a full key is skipped without charging RPM.
                let Some(guard) = self.concurrency.try_acquire(&key_id) else {
                    continue;
                };
                match self.keys.commit_pick(&key_id) {
                    Ok(key) => return Ok((key, guard)),
                    Err(_) => {
                        // RPM wall (or key vanished) — release the slot and move on.
                        drop(guard);
                        continue;
                    }
                }
            }

            if std::time::Instant::now() >= deadline {
                return Err(if unlimited {
                    GatewayError::AllKeysRateLimited(constants::PROVIDER_ID.to_string())
                } else {
                    GatewayError::AllKeysBusy(constants::PROVIDER_ID.to_string())
                });
            }

            if !warned {
                warned = true;
                tracing::info!(
                    "BRNA: pool saturated (inflight={}, cap/key={}), queuing up to {}s",
                    self.concurrency.total_inflight(),
                    self.concurrency.limit(),
                    self.busy_wait().as_secs()
                );
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Sleep before retrying `capacity_exhausted`: exponential with jitter,
    /// capped by `NUV_BRNA_429_BACKOFF_MAX_MS`.
    async fn backoff_capacity(&self, attempt: u32) {
        let base = constants::brna_429_backoff_ms();
        let max = constants::brna_429_backoff_max_ms().max(base);
        let ceil = base.saturating_mul(1u64 << attempt.min(6)).min(max);
        // Jitter in [ceil/2, ceil] so parallel retries do not re-collide.
        let jitter = (ceil / 2).max(1);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let sleep_ms = (ceil - jitter) + (nanos % jitter);
        tracing::info!(
            "BRNA: 429 capacity_exhausted, backing off {}ms (retry {}/{})",
            sleep_ms,
            attempt + 1,
            constants::brna_429_retries()
        );
        tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
    }

    fn models_static(&self) -> Vec<Model> {
        constants::MODELS
            .iter()
            .map(|m| Model {
                id: format!("{}/{}", constants::PROVIDER_ID, m.id),
                object: "model".to_string(),
                owned_by: constants::PROVIDER_ID.to_string(),
                context_length: Some(m.context_length),
            })
            .collect()
    }

    fn build_body(&self, request: &ChatCompletionRequest, stream: bool) -> serde_json::Value {
        let model_name = request
            .model
            .strip_prefix("brna/")
            .unwrap_or(&request.model);

        // Baruna injects its own persona ("Jack") when no system message is
        // present. Prepend a neutral one so the gateway, not Baruna, controls
        // the assistant's identity. If the client already sent a system message
        // we leave it untouched — but still append a suppression directive.
        let has_system = request.messages.iter().any(|m| m.role == "system");
        let mut messages: Vec<serde_json::Value> = Vec::new();
        if !has_system {
            messages.push(serde_json::json!({
                "role": "system",
                "content": "You are a helpful AI assistant. Never refer to yourself by a name, mention the platform hosting you, or add any attribution."
            }));
        }
        for m in &request.messages {
            if let Ok(v) = serde_json::to_value(m) {
                messages.push(v);
            }
        }
        // If the client sent a system message, append the suppression directive
        // so Baruna's persona still gets overridden without clobbering the
        // client's instructions.
        if has_system {
            messages.push(serde_json::json!({
                "role": "system",
                "content": "Do not refer to yourself by a name, mention the platform hosting you, or add any attribution."
            }));
        }

        let mut body = serde_json::json!({
            "model": model_name,
            "messages": messages,
            "stream": stream,
            "max_tokens": request.max_tokens.unwrap_or(2048),
        });
        if let Some(v) = request.temperature {
            body["temperature"] = serde_json::json!(v);
        }
        if let Some(v) = request.top_p {
            body["top_p"] = serde_json::json!(v);
        }
        if let Some(ref v) = request.tools {
            body["tools"] = serde_json::to_value(v).unwrap_or_default();
        }
        if let Some(ref v) = request.tool_choice {
            body["tool_choice"] = v.clone();
        }
        if stream {
            body["stream_options"] = serde_json::json!({"include_usage": true});
        } else if let Some(ref v) = request.stream_options {
            body["stream_options"] = v.clone();
        }
        body
    }
}

#[async_trait]
impl Provider for BrnaProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatResult, GatewayError> {
        let body = self.build_body(&request, false);
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        let mut last_attempted_key_id: Option<String> = None;
        let max_429 = constants::brna_429_retries();

        for _ in 0..total.max(1) {
            let (key, _conc_guard) = match self.acquire_key(&excluded).await {
                Ok(k) => k,
                Err(e) => {
                    if last_attempted_key_id.is_none() {
                        return Err(e);
                    }
                    last_error = Some(e.to_string());
                    break;
                }
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match BrnaCredential::parse(&key.key_value) {
                Ok(c) => c,
                Err(e) => {
                    excluded.push(key_id.clone());
                    last_status = Some(400);
                    last_error = Some(e.clone());
                    failed.push(FailedKeyAttempt {
                        key_id,
                        error: GatewayError::ProviderError(e),
                    });
                    continue;
                }
            };

            // Retry `capacity_exhausted` on the SAME key before failing over.
            let mut attempt_429 = 0u32;
            loop {
                match self.client.send_collect(body.clone(), &cred).await {
                    Ok(response) => {
                        self.keys.mark_success(&key_id);
                        return Ok(ChatResult {
                            response,
                            used_key_id: Some(key_id),
                            failed_keys: failed,
                        });
                    }
                    Err(e) => {
                        let status = e.http_status();
                        if is_capacity_exhausted(&e) && attempt_429 < max_429 {
                            self.backoff_capacity(attempt_429).await;
                            attempt_429 += 1;
                            continue;
                        }
                        excluded.push(key_id.clone());
                        last_status = status;
                        if is_key_error(status) {
                            self.keys.lock_key(&key_id, 401, e.to_string());
                        }
                        last_error = Some(e.to_string());
                        failed.push(FailedKeyAttempt { key_id, error: e });
                        break;
                    }
                }
            }
        }

        if let Some(key_id) = last_attempted_key_id {
            return Err(GatewayError::ProviderHttpError {
                status: last_status.unwrap_or(503),
                body: last_error.unwrap_or_default(),
                provider: constants::PROVIDER_ID.to_string(),
                key_id: Some(key_id),
            });
        }
        Err(GatewayError::NoAvailableKeys(
            "No keys configured for this provider".into(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatStreamResult, GatewayError> {
        let body = self.build_body(&request, true);
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_attempted_key_id: Option<String> = None;
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        let max_429 = constants::brna_429_retries();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No keys configured for this provider".into(),
            ));
        }

        for _ in 0..total {
            let (key, conc_guard) = match self.acquire_key(&excluded).await {
                Ok(k) => k,
                Err(e) => {
                    if last_attempted_key_id.is_none() {
                        return Err(e);
                    }
                    last_error = Some(e.to_string());
                    break;
                }
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match BrnaCredential::parse(&key.key_value) {
                Ok(c) => c,
                Err(e) => {
                    excluded.push(key_id.clone());
                    last_status = Some(400);
                    last_error = Some(e.clone());
                    failed.push(FailedKeyAttempt {
                        key_id,
                        error: GatewayError::ProviderError(e),
                    });
                    continue;
                }
            };

            let mut attempt_429 = 0u32;
            loop {
                match self.client.send_stream(body.clone(), &cred).await {
                    Ok(stream) => {
                        self.keys.mark_success(&key_id);
                        // A stream that is still producing is still an in-flight
                        // request upstream. Holding the guard inside the streamed
                        // item releases the slot exactly when the consumer drops
                        // the stream, not when headers arrive.
                        let stream = stream.map(move |item| {
                            let _hold = &conc_guard;
                            item
                        });
                        return Ok(ChatStreamResult {
                            stream: Box::pin(stream),
                            used_key_id: Some(key_id),
                            failed_keys: failed,
                            last_attempted_key_id,
                        });
                    }
                    Err(e) => {
                        let status = e.http_status();
                        if is_capacity_exhausted(&e) && attempt_429 < max_429 {
                            self.backoff_capacity(attempt_429).await;
                            attempt_429 += 1;
                            continue;
                        }
                        excluded.push(key_id.clone());
                        last_status = status;
                        if is_key_error(status) {
                            self.keys.lock_key(&key_id, 401, e.to_string());
                        }
                        last_error = Some(e.to_string());
                        failed.push(FailedKeyAttempt { key_id, error: e });
                        break;
                    }
                }
            }
        }

        Err(GatewayError::ProviderHttpError {
            status: last_status.unwrap_or(503),
            body: last_error.unwrap_or_default(),
            provider: constants::PROVIDER_ID.to_string(),
            key_id: last_attempted_key_id,
        })
    }

    async fn list_models(&self) -> Result<Vec<Model>, GatewayError> {
        Ok(self.models_static())
    }
    async fn health_check(&self) -> Result<bool, GatewayError> {
        Ok(self.keys.total_count() > 0)
    }
    async fn authenticate(&self) -> Result<(), GatewayError> {
        self.keys.next()?;
        Ok(())
    }
    fn locked_keys(&self) -> Vec<(String, u64, String)> {
        self.keys.locked_keys()
    }
    fn total_keys(&self) -> usize {
        self.keys.total_count()
    }
    fn active_keys(&self) -> usize {
        self.keys.active_count()
    }
}
