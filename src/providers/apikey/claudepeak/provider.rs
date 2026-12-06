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

use super::auth::ClpCredential;
use super::client::ClpClient;
use super::constants;

/// ClaudePeak provider — only locks keys on 401 (dead credential).
/// All other statuses (400/402/403/404/429/5xx) leave the key available.
///
/// Same two guards as Baruna Dev, because this upstream shows the same failure
/// shape: a per-key cap on *simultaneous* requests, answered with
/// `429 capacity_exhausted`, which a per-minute RPM window cannot see.
/// 1. `ConcurrencyTracker` — at most `NUV_CLP_CONCURRENCY` in flight per key;
///    a saturated pool makes requests queue (bounded) instead of failing.
/// 2. `capacity_exhausted` retry — backoff + retry the SAME key before failing
///    over, so a burst never turns into hammering (which is what gets banned).
pub struct ClpProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: ClpClient,
    concurrency: ConcurrencyTracker,
}

/// True only for a dead credential. **Never** 429.
fn is_key_error(status: Option<u16>) -> bool {
    matches!(status, Some(401))
}

/// Upstream "too many in flight on this key" answer — transient and retryable
/// on the SAME key. A quota/billing 429 must not be retried this way.
fn is_capacity_exhausted(err: &GatewayError) -> bool {
    match err {
        GatewayError::ProviderHttpError { status, body, .. } if *status == 429 => {
            let b = body.to_ascii_lowercase();
            b.contains("capacity_exhausted") || b.contains("capacity exhausted")
        }
        _ => false,
    }
}

impl ClpProvider {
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
                .with_rpm(constants::clp_rpm()),
            client: ClpClient::new(),
            concurrency: ConcurrencyTracker::new(constants::clp_concurrency()),
        }
    }

    fn busy_wait(&self) -> Duration {
        Duration::from_secs(constants::clp_busy_wait_secs())
    }

    /// Pick a key with both a free RPM slot and a free concurrency slot,
    /// returning the guard so the slot is held for the whole request.
    /// RPM slots are charged only for the key actually dialled.
    async fn acquire_key(
        &self,
        excluded: &[String],
    ) -> Result<(ApiKey, ConcurrencyGuard), GatewayError> {
        let deadline = std::time::Instant::now() + self.busy_wait();
        let mut warned = false;
        let unlimited = self.concurrency.is_unlimited();

        loop {
            for key_id in self.keys.available_key_ids(excluded) {
                let Some(guard) = self.concurrency.try_acquire(&key_id) else {
                    continue;
                };
                match self.keys.commit_pick(&key_id) {
                    Ok(key) => return Ok((key, guard)),
                    Err(_) => {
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
                    "CLP: pool saturated (inflight={}, cap/key={}), queuing up to {}s",
                    self.concurrency.total_inflight(),
                    self.concurrency.limit(),
                    self.busy_wait().as_secs()
                );
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Exponential backoff with jitter before retrying `capacity_exhausted`.
    async fn backoff_capacity(&self, attempt: u32) {
        let base = constants::clp_429_backoff_ms();
        let max = constants::clp_429_backoff_max_ms().max(base);
        let ceil = base.saturating_mul(1u64 << attempt.min(6)).min(max);
        let jitter = (ceil / 2).max(1);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let sleep_ms = (ceil - jitter) + (nanos % jitter);
        tracing::info!(
            "CLP: 429 capacity_exhausted, backing off {}ms (retry {}/{})",
            sleep_ms,
            attempt + 1,
            constants::clp_429_retries()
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
            .strip_prefix("clp/")
            .unwrap_or(&request.model);
        let mut body = serde_json::json!({
            "model": model_name,
            "messages": request.messages.iter().filter_map(|m| serde_json::to_value(m).ok()).collect::<Vec<_>>(),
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
impl Provider for ClpProvider {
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
        let max_429 = constants::clp_429_retries();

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
            let cred = match ClpCredential::parse(&key.key_value) {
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
            "No ClaudePeak keys configured".into(),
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
        let max_429 = constants::clp_429_retries();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No ClaudePeak keys configured".into(),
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
            let cred = match ClpCredential::parse(&key.key_value) {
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
                        // A stream still producing is still in-flight upstream:
                        // hold the guard inside the streamed item so the slot is
                        // released when the consumer drops the stream.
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
