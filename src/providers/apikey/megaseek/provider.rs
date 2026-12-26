use async_trait::async_trait;
use std::sync::Arc;

use sqlx::PgPool;

use crate::db::models::ApiKey;
use crate::error::GatewayError;
use crate::providers::key_manager::KeyManager;
use crate::providers::result::{ChatResult, ChatStreamResult, FailedKeyAttempt};
use crate::providers::traits::Provider;
use crate::services::proxy_pool::{self, Candidate};
use crate::types::chat::ChatCompletionRequest;
use crate::types::chat::{ChatCompletionChunk, ChatCompletionResponse};
use crate::types::model::Model;
use crate::types::provider::ProviderMetadata;

use super::auth::MSCredential;
use super::client::MSClient;
use super::concurrency::{ConcurrencyGuard, ConcurrencyTracker};
use super::constants;

/// Megaseek provider — only locks keys on 401 (dead credential). All other
/// statuses (400/402/403/404/429/5xx) leave the key available.
///
/// Locally throttled on two axes to stay under the upstream per-account budget:
/// - RPM (default 10/key) via KeyManager's sliding window;
/// - concurrency (default 3 in-flight/key) via ConcurrencyTracker.
pub struct MSProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: MSClient,
    concurrency: ConcurrencyTracker,
}

fn is_key_error(status: Option<u16>) -> bool {
    matches!(status, Some(401))
}

/// How many short waits before giving up when every key is over RPM.
const RPM_WAIT_TRIES: u32 = 3;
const RPM_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

impl MSProvider {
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
                .with_rpm(constants::ms_rpm()),
            client: MSClient::new(),
            concurrency: ConcurrencyTracker::new(constants::ms_concurrency()),
        }
    }

    /// Acquire a key that is both under its RPM cap and has a free concurrency
    /// slot, returning the concurrency guard alongside the key. Waits briefly
    /// (RPM_WAIT_TRIES × RPM_WAIT) when the pool is momentarily saturated, then
    /// surfaces 429 if still saturated.
    async fn acquire_key(
        &self,
        excluded: &[String],
    ) -> Result<(ApiKey, ConcurrencyGuard), GatewayError> {
        let mut waits = 0u32;
        let mut skip: Vec<String> = excluded.to_vec();
        loop {
            match self.keys.next_excluding(None, &skip) {
                Ok(key) => match self.concurrency.try_acquire(&key.id) {
                    Some(guard) => return Ok((key, guard)),
                    None => {
                        // Key has a free RPM slot but no concurrency slot —
                        // exclude it this round and try another key.
                        skip.push(key.id.clone());
                        continue;
                    }
                },
                Err(e @ GatewayError::AllKeysRateLimited(_)) => {
                    if waits >= RPM_WAIT_TRIES {
                        return Err(e);
                    }
                    waits += 1;
                    tracing::info!(
                        "MS: all keys over RPM cap, waiting {}s (try {}/{})",
                        RPM_WAIT.as_secs(),
                        waits,
                        RPM_WAIT_TRIES
                    );
                    tokio::time::sleep(RPM_WAIT).await;
                }
                Err(e) => return Err(e),
            }
        }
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
        let model_name = request.model.strip_prefix("ms/").unwrap_or(&request.model);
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

fn is_network_error(e: &GatewayError) -> bool {
    matches!(e, GatewayError::ProviderError(m) if m.starts_with("MS network:"))
}

impl MSProvider {
    /// Sends through the provider's proxy plan (empty plan = direct).
    /// Transport failures rotate to the next proxy; a real upstream answer
    /// (4xx/5xx) is returned immediately so HTTP semantics stay intact.
    async fn send_collect(
        &self,
        body: &serde_json::Value,
        cred: &MSCredential,
        proxies: &[Candidate],
    ) -> Result<ChatCompletionResponse, GatewayError> {
        if proxies.is_empty() {
            return self.client.send_collect(body.clone(), cred).await;
        }
        let mut last: Option<GatewayError> = None;
        for cand in proxies {
            match self
                .client
                .send_collect_via(&cand.client, body.clone(), cred)
                .await
            {
                Ok(r) => return Ok(r),
                Err(e) if is_network_error(&e) => {
                    tracing::warn!(proxy = %cand.url, error = %e, "megaseek proxy unreachable, rotating");
                    last = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| GatewayError::ProviderError("all proxies unreachable".into())))
    }

    async fn send_stream(
        &self,
        body: &serde_json::Value,
        cred: &MSCredential,
        proxies: &[Candidate],
    ) -> Result<
        futures::stream::BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>,
        GatewayError,
    > {
        if proxies.is_empty() {
            return self.client.send_stream(body.clone(), cred).await;
        }
        let mut last: Option<GatewayError> = None;
        for cand in proxies {
            match self
                .client
                .send_stream_via(&cand.client, body.clone(), cred)
                .await
            {
                Ok(s) => return Ok(s),
                Err(e) if is_network_error(&e) => {
                    tracing::warn!(proxy = %cand.url, error = %e, "megaseek proxy unreachable, rotating");
                    last = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| GatewayError::ProviderError("all proxies unreachable".into())))
    }
}

#[async_trait]
impl Provider for MSProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatResult, GatewayError> {
        let body = self.build_body(&request, false);
        let proxies = proxy_pool::plan(constants::PROVIDER_ID).await;
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        let mut last_attempted_key_id: Option<String> = None;
        for _ in 0..total {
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
            let cred = match MSCredential::parse(&key.key_value) {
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
            match self.send_collect(&body, &cred, &proxies).await {
                Ok(response) => {
                    self.keys.mark_success(&key_id);
                    return Ok(ChatResult {
                        response,
                        used_key_id: Some(key_id),
                        failed_keys: failed,
                    });
                }
                Err(e) => {
                    excluded.push(key_id.clone());
                    last_status = e.http_status();
                    if is_key_error(last_status) {
                        self.keys.lock_key(&key_id, 401, e.to_string());
                    }
                    last_error = Some(e.to_string());
                    failed.push(FailedKeyAttempt { key_id, error: e });
                    continue;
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
            "No Megaseek keys configured".into(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatStreamResult, GatewayError> {
        let body = self.build_body(&request, true);
        let proxies = proxy_pool::plan(constants::PROVIDER_ID).await;
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_attempted_key_id: Option<String> = None;
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No Megaseek keys configured".into(),
            ));
        }
        for _ in 0..total {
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
            let cred = match MSCredential::parse(&key.key_value) {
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
            match self.send_stream(&body, &cred, &proxies).await {
                Ok(stream) => {
                    self.keys.mark_success(&key_id);
                    return Ok(ChatStreamResult {
                        stream,
                        used_key_id: Some(key_id),
                        failed_keys: failed,
                        last_attempted_key_id,
                    });
                }
                Err(e) => {
                    excluded.push(key_id.clone());
                    last_status = e.http_status();
                    if is_key_error(last_status) {
                        self.keys.lock_key(&key_id, 401, e.to_string());
                    }
                    last_error = Some(e.to_string());
                    failed.push(FailedKeyAttempt { key_id, error: e });
                    continue;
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
