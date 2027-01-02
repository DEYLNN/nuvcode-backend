use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;

use sqlx::PgPool;

use crate::db::models::ApiKey;
use crate::error::GatewayError;
use crate::providers::key_manager::KeyManager;
use crate::providers::result::{ChatResult, ChatStreamResult, FailedKeyAttempt};
use crate::providers::traits::Provider;
use crate::types::chat::ChatCompletionRequest;
use crate::types::model::Model;
use crate::types::provider::ProviderMetadata;

use super::auth::FrpCredential;
use super::client::FrpClient;
use super::constants;
use super::mapper::FrpMapper;

const RATE_LIMIT_COOLDOWN: Duration = Duration::from_secs(15 * 60);

/// 429 uses a fixed 15-minute cooldown. It never deactivates the key or
/// increments the consecutive-error counter; 401 still locks as invalid credentials.
fn should_lock_error(status: u16) -> bool {
    status == 401
}

fn should_retry_status(status: u16) -> bool {
    status != 409
}

fn attach_key_id(error: GatewayError, key_id: &str) -> GatewayError {
    match error {
        GatewayError::ProviderHttpError {
            status,
            body,
            provider,
            ..
        } => GatewayError::ProviderHttpError {
            status,
            body,
            provider,
            key_id: Some(key_id.to_string()),
        },
        other => other,
    }
}

pub struct FrpProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: FrpClient,
    mapper: FrpMapper,
}

impl FrpProvider {
    pub fn new_with_keys(keys: Vec<ApiKey>, db: Arc<PgPool>) -> Self {
        Self::new_with_keys_and_client(keys, db, FrpClient::new())
    }

    fn new_with_keys_and_base_url(
        keys: Vec<ApiKey>,
        db: Arc<PgPool>,
        base_url: impl Into<String>,
    ) -> Self {
        Self::new_with_keys_and_client(keys, db, FrpClient::with_base_url(base_url))
    }

    fn new_with_keys_and_client(keys: Vec<ApiKey>, db: Arc<PgPool>, client: FrpClient) -> Self {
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
            keys: KeyManager::new_with_pool(keys, constants::PROVIDER_ID, Some((*db).clone())),
            client,
            mapper: FrpMapper,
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

/// Reject image input locally.
///
/// freepi's upstream answers 403 `image_input_not_allowed` for any request
/// carrying an image part, so dispatching one burns a key attempt and an
/// upstream round-trip for a guaranteed failure. Both entry points call this
/// first: the gateway route AND the combo/node tier loop (which dispatches to
/// `chat_completion` directly, bypassing `api/chat/mod.rs`).
fn reject_images(request: &ChatCompletionRequest) -> Result<(), GatewayError> {
    let has_images = request
        .messages
        .iter()
        .any(|m| m.content.as_ref().map(|c| c.has_images()).unwrap_or(false));
    if has_images {
        return Err(GatewayError::ImagesNotSupported {
            model: request.model.clone(),
        });
    }
    Ok(())
}

#[async_trait]
impl Provider for FrpProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatResult, GatewayError> {
        reject_images(&request)?;
        let body = self.mapper.build_body(&request, false);
        // Per-conversation serialization hint for the freepi bridge.
        let conversation_id = request.conversation_id.clone();
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        let mut last_attempted_key_id: Option<String> = None;
        for _ in 0..total {
            let key = match self.keys.next_excluding(None, &excluded) {
                Ok(key) => key,
                Err(_) => break,
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match FrpCredential::parse(&key.key_value) {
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
            match self.client.send_collect(body.clone(), &cred, conversation_id.as_deref()).await {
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
                    if !should_retry_status(st) {
                        // Conversation conflicts are request-scoped, not key-scoped:
                        // return this 409 without trying another FreePi credential.
                        return Err(attach_key_id(e, &key_id));
                    }
                    let msg = e.to_string();
                    if st == 429 {
                        self.keys.cooldown_key(&key_id, st, msg.clone(), RATE_LIMIT_COOLDOWN);
                    } else if should_lock_error(st) {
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
            "No freepi keys configured".into(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatStreamResult, GatewayError> {
        reject_images(&request)?;
        let body = self.mapper.build_body(&request, true);
        // Per-conversation serialization hint for the freepi bridge.
        let conversation_id = request.conversation_id.clone();
        let mut failed: Vec<FailedKeyAttempt> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut last_attempted_key_id: Option<String> = None;
        let mut last_error: Option<String> = None;
        let mut last_status: Option<u16> = None;
        let total = self.keys.total_count();
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No freepi keys configured".into(),
            ));
        }
        for _ in 0..total {
            let key = match self.keys.next_excluding(None, &excluded) {
                Ok(key) => key,
                Err(_) => break,
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match FrpCredential::parse(&key.key_value) {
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
            match self.client.send_stream(body.clone(), &cred, conversation_id.as_deref()).await {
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
                    let st = e.http_status().unwrap_or(502);
                    if !should_retry_status(st) {
                        // Conversation conflicts are request-scoped, not key-scoped:
                        // return this 409 without trying another FreePi credential.
                        return Err(attach_key_id(e, &key_id));
                    }
                    let msg = e.to_string();
                    if st == 429 {
                        self.keys.cooldown_key(&key_id, st, msg.clone(), RATE_LIMIT_COOLDOWN);
                    } else if should_lock_error(st) {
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

    /// freepi's upstream rejects every image request with 403
    /// `image_input_not_allowed`. Declaring that here turns it into an instant
    /// local 400 instead of a wasted upstream round-trip + burned key budget.
    fn accepts_images(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{should_lock_error, should_retry_status, FrpProvider};
    use crate::providers::traits::Provider;

    #[test]
    fn freepi_provider_409_is_not_retried_and_other_statuses_remain_retryable() {
        assert!(!should_retry_status(409));
        for status in [400u16, 401, 403, 408, 429, 500, 502, 503, 504] {
            assert!(should_retry_status(status), "{status} retry/failover behavior preserved");
        }
    }

    #[tokio::test]
    async fn freepi_non_stream_409_returns_status_and_openai_error_without_retry() {
        let (base_url, request_count, server) = spawn_conflict_server(409).await;
        let provider = test_provider(&base_url);
        let error = match provider.chat_completion(test_request(false)).await {
            Ok(_) => panic!("409 must fail this request"),
            Err(error) => error,
        };
        server.abort();

        assert_eq!(request_count.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(error.http_status(), Some(409));
        let response = axum::response::IntoResponse::into_response(error);
        assert_eq!(response.status(), axum::http::StatusCode::CONFLICT);
        let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["type"], "upstream_error");
        assert_eq!(value["error"]["code"], "provider_http_409");
    }

    #[tokio::test]
    async fn freepi_pre_stream_409_returns_status_and_openai_error_without_retry() {
        let (base_url, request_count, server) = spawn_conflict_server(409).await;
        let provider = test_provider(&base_url);
        let error = match provider.chat_completion_stream(test_request(true)).await {
            Ok(_) => panic!("pre-stream 409 must fail before returning an SSE stream"),
            Err(error) => error,
        };
        server.abort();

        assert_eq!(request_count.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(error.http_status(), Some(409));
        let response = axum::response::IntoResponse::into_response(error);
        assert_eq!(response.status(), axum::http::StatusCode::CONFLICT);
        let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["type"], "upstream_error");
        assert_eq!(value["error"]["code"], "provider_http_409");
    }

    #[tokio::test]
    async fn freepi_retries_other_retryable_upstream_errors() {
        let (base_url, request_count, server) = spawn_status_server(vec![500, 200]).await;
        let provider = test_provider(&base_url);
        let result = provider
            .chat_completion(test_request(false))
            .await
            .expect("500 remains retryable across provider keys");
        server.abort();

        assert_eq!(request_count.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(result.used_key_id.as_deref(), Some("key-two"));
    }

    async fn spawn_conflict_server(
        status: u16,
    ) -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        spawn_status_server(vec![status]).await
    }

    async fn spawn_status_server(
        statuses: Vec<u16>,
    ) -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use axum::{routing::post, Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let count = std::sync::Arc::new(AtomicUsize::new(0));
        let count_for_handler = count.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let count = count_for_handler.clone();
                let statuses = statuses.clone();
                async move {
                    let attempt = count.fetch_add(1, Ordering::SeqCst);
                    let status = statuses.get(attempt).copied().unwrap_or(500);
                    if status == 200 {
                        (
                            axum::http::StatusCode::OK,
                            Json(serde_json::json!({
                                "id":"test-id",
                                "choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
                            })),
                        )
                    } else {
                        (
                            axum::http::StatusCode::from_u16(status).unwrap(),
                            Json(serde_json::json!({"error":{"message":"conversation conflict"}})),
                        )
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{address}"), count, server)
    }

    fn test_provider(base_url: &str) -> FrpProvider {
        let keys = vec![test_key("key-one"), test_key("key-two")];
        FrpProvider::new_with_keys_and_base_url(
            keys,
            std::sync::Arc::new(sqlx::postgres::PgPoolOptions::new().connect_lazy("postgres://user:password@localhost/test").unwrap()),
            base_url,
        )
    }

    fn test_key(id: &str) -> crate::db::models::ApiKey {
        crate::db::models::ApiKey {
            id: id.to_string(),
            provider_id: super::constants::PROVIDER_ID.to_string(),
            key_value: format!("credential-{id}"),
            label: None,
            is_active: true,
            last_used_at: None,
            consecutive_use_count: 0,
            consecutive_error_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    fn test_request(stream: bool) -> crate::types::chat::ChatCompletionRequest {
        crate::types::chat::ChatCompletionRequest {
            model: "frp/test-model".to_string(),
            messages: vec![crate::types::chat::Message {
                role: "user".to_string(),
                content: Some("test".to_string().into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            temperature: None,
            max_tokens: None,
            top_p: None,
            stream: Some(stream),
            stream_options: None,
            tools: None,
            reasoning_effort: None,
            tool_choice: None,
            mask: None,
            devora_debug_id: None,
            conversation_id: None,
        }
    }

    #[test]
    fn dead_credential_401_locks() {
        assert!(should_lock_error(401));
    }

    #[test]
    fn rate_limit_429_uses_temporary_cooldown_not_deactivation() {
        assert!(!should_lock_error(429), "429 is handled by a fixed temporary cooldown");
    }

    #[test]
    fn transient_and_server_errors_never_lock() {
        for status in [400u16, 402, 403, 408, 500, 502, 503, 504] {
            assert!(!should_lock_error(status), "{status} must stay retryable");
        }
    }
    /// Image input must never reach freepi's upstream: it answers 403
    /// `image_input_not_allowed`, so a dispatched request is a guaranteed
    /// failure that still burns a key attempt.
    #[tokio::test]
    async fn image_request_is_rejected_locally_without_touching_upstream() {
        let (base_url, request_count, server) = spawn_status_server(vec![200]).await;
        let provider = test_provider(&base_url);
        let mut request = test_request(false);
        request.messages[0].content = Some(crate::types::chat::MessageContent::Parts(vec![
            crate::types::chat::ContentPart(serde_json::json!({
                "type": "text", "text": "what colour?"
            })),
            crate::types::chat::ContentPart(serde_json::json!({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AAAA"}
            })),
        ]));

        let error = match provider.chat_completion(request).await {
            Ok(_) => panic!("image input must be rejected"),
            Err(error) => error,
        };

        assert_eq!(
            request_count.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "upstream must not be contacted at all"
        );
        server.abort();
        let response = axum::response::IntoResponse::into_response(error);
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["code"], "images_not_supported");
    }

    #[tokio::test]
    async fn image_request_is_rejected_locally_on_stream_path_too() {
        let (base_url, request_count, server) = spawn_status_server(vec![200]).await;
        let provider = test_provider(&base_url);
        let mut request = test_request(true);
        request.messages[0].content = Some(crate::types::chat::MessageContent::Parts(vec![
            crate::types::chat::ContentPart(serde_json::json!({
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png"}
            })),
        ]));

        let error = match provider.chat_completion_stream(request).await {
            Ok(_) => panic!("image input must be rejected before opening a stream"),
            Err(error) => error,
        };
        assert_eq!(request_count.load(std::sync::atomic::Ordering::SeqCst), 0);
        server.abort();
        assert_eq!(error.http_status(), Some(400));
    }

    /// The capability sits on the provider, and the default must stay permissive
    /// so every other provider keeps forwarding images verbatim.
    #[tokio::test]
    async fn freepi_declares_it_does_not_accept_images() {
        let provider = test_provider("http://127.0.0.1:1");
        assert!(!provider.accepts_images());
    }
}
