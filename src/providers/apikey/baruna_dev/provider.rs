use async_trait::async_trait;
use futures::StreamExt;
use std::sync::Arc;
use std::time::Duration;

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
use super::mapper::BrnaMapper;

/// Baruna Dev locks a key only when the upstream returns HTTP 401.
fn should_lock_error(status: u16) -> bool {
    status == 401
}

pub struct BrnaProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: BrnaClient,
    mapper: BrnaMapper,
    concurrency: ConcurrencyTracker,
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
            validate_url: constants::provider_spec().validate_url.to_string(),
        };
        Self {
            metadata,
            keys: KeyManager::new_with_pool(keys, constants::PROVIDER_ID, Some((*db).clone()))
                .with_rpm(constants::brna_rpm()),
            client: BrnaClient::new(),
            mapper: BrnaMapper,
            concurrency: ConcurrencyTracker::new(constants::brna_concurrency()),
        }
    }

    fn busy_wait(&self) -> Duration {
        Duration::from_secs(constants::brna_busy_wait_secs())
    }

    /// Select one key that has both a free RPM slot and concurrency slot.
    /// Hold the guard until the full request/stream lifetime has completed.
    async fn acquire_key(
        &self,
        excluded: &[String],
    ) -> Result<(ApiKey, ConcurrencyGuard), GatewayError> {
        let deadline = std::time::Instant::now() + self.busy_wait();
        let unlimited = self.concurrency.is_unlimited();
        let mut warned = false;

        loop {
            for key_id in self.keys.available_key_ids(excluded) {
                let Some(guard) = self.concurrency.try_acquire(&key_id) else {
                    continue;
                };
                match self.keys.commit_pick(&key_id) {
                    Ok(key) => return Ok((key, guard)),
                    Err(_) => drop(guard),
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
        let body = self.mapper.build_body(&request, false);
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let mut last_attempted_key_id: Option<String> = None;
        let total = self.keys.total_count();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No Baruna Dev keys configured".into(),
            ));
        }
        for _ in 0..total {
            let (key, _concurrency_guard) = match self.acquire_key(&excluded).await {
                Ok(key) => key,
                Err(error) => {
                    if last_attempted_key_id.is_none() {
                        return Err(error);
                    }
                    last_error = Some(error.to_string());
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
            match self
                .client
                .send_collect(body.clone(), &cred, request.devora_debug_id.as_deref())
                .await
            {
                Ok(response) => {
                    self.keys.mark_success(&key_id);
                    return Ok(ChatResult {
                        response,
                        used_key_id: Some(key_id),
                        failed_keys: failed,
                    });
                }
                Err(e) => {
                    let st = e.http_status().unwrap_or(502);
                    let msg = e.to_string();
                    if should_lock_error(st) {
                        self.keys.lock_key(&key_id, st, msg.clone());
                    }
                    excluded.push(key_id.clone());
                    last_status = Some(st);
                    last_error = Some(msg);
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
            "No Baruna Dev keys configured".into(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatStreamResult, GatewayError> {
        let body = self.mapper.build_body(&request, true);
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_attempted_key_id: Option<String> = None;
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No Baruna Dev keys configured".into(),
            ));
        }
        for _ in 0..total {
            let (key, concurrency_guard) = match self.acquire_key(&excluded).await {
                Ok(key) => key,
                Err(error) => {
                    if last_attempted_key_id.is_none() {
                        return Err(error);
                    }
                    last_error = Some(error.to_string());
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
            match self
                .client
                .send_stream(body.clone(), &cred, request.devora_debug_id.clone())
                .await
            {
                Ok(stream) => {
                    self.keys.mark_success(&key_id);
                    let stream = stream.map(move |item| {
                        let _hold = &concurrency_guard;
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
                    let st = e.http_status().unwrap_or(502);
                    let msg = e.to_string();
                    if should_lock_error(st) {
                        self.keys.lock_key(&key_id, st, msg.clone());
                    }
                    excluded.push(key_id.clone());
                    last_status = Some(st);
                    last_error = Some(msg);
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

#[cfg(test)]
mod tests {
    use super::should_lock_error;

    #[test]
    fn local_gate_defaults_match_brna_limits() {
        // Defaults are asserted through the pure parser: the live process reads
        // `NUV_BRNA_RPM` from the environment, so asserting `brna_rpm()` directly
        // would fail whenever the deployment overrides the default.
        assert_eq!(super::constants::parse_rpm(None), 45);
        assert_eq!(super::constants::parse_rpm(Some("50")), 50);
        assert_eq!(super::constants::parse_rpm(Some(" 0 ")), 0);
        assert_eq!(super::constants::parse_rpm(Some("not-a-number")), 45);
        assert_eq!(super::constants::parse_concurrency(None), 3);
        assert_eq!(super::constants::parse_concurrency(Some("5")), 5);
        assert_eq!(super::constants::parse_concurrency(Some(" 0 ")), 0);
        assert_eq!(super::constants::parse_concurrency(Some("abc")), 3);
    }

    #[test]
    fn forbidden_403_does_not_lock() {
        assert!(!should_lock_error(403), "403 must stay retryable");
    }

    #[test]
    fn dead_credential_401_locks() {
        assert!(should_lock_error(401));
    }

    #[test]
    fn transient_and_server_errors_never_lock() {
        for status in [400u16, 402, 408, 429, 500, 502, 503, 504] {
            assert!(!should_lock_error(status), "{status} must stay retryable");
        }
    }
}
