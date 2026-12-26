use async_trait::async_trait;
use std::sync::Arc;

use sqlx::PgPool;

use crate::db::models::ApiKey;
use crate::error::GatewayError;
use crate::providers::key_manager::KeyManager;
use crate::providers::result::{ChatResult, ChatStreamResult, FailedKeyAttempt};
use crate::providers::traits::Provider;
use crate::types::chat::ChatCompletionRequest;
use crate::types::model::Model;
use crate::types::provider::ProviderMetadata;

use super::auth::AgrCredential;
use super::client::AgrClient;
use super::constants;

/// Agent Router provider — errors do not lock or deactivate keys. Each request
/// tries every key at most once, then returns the last upstream error.
pub struct AgrProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: AgrClient,
    db: Option<PgPool>,
}

impl AgrProvider {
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
        let db_pool = Some((*db).clone());
        Self {
            metadata,
            keys: KeyManager::new_with_pool(keys, constants::PROVIDER_ID, Some((*db).clone())),
            client: AgrClient::new(),
            db: db_pool,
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

    fn is_responses_model(&self, request: &ChatCompletionRequest) -> bool {
        let model_name = request.model.strip_prefix("agr/").unwrap_or(&request.model);
        constants::RESPONSES_ONLY_MODELS
            .iter()
            .any(|m| *m == model_name)
    }

    fn build_body(&self, request: &ChatCompletionRequest, stream: bool) -> serde_json::Value {
        let model_name = request.model.strip_prefix("agr/").unwrap_or(&request.model);

        if self.is_responses_model(request) {
            let mut body = serde_json::json!({
                "model": model_name,
                "input": request.messages.iter().map(responses_input_item).collect::<Vec<_>>(),
                "stream": stream,
                "max_output_tokens": request.max_tokens.unwrap_or(2048),
            });
            if let Some(v) = request.temperature {
                body["temperature"] = serde_json::json!(v);
            }
            if let Some(v) = request.top_p {
                body["top_p"] = serde_json::json!(v);
            }
            return body;
        }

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
        // Force include_usage on stream — required for upstream to send
        // the terminal usage chunk; without it usage tracking sees 0 tokens.
        if stream {
            body["stream_options"] = serde_json::json!({"include_usage": true});
        } else if let Some(ref v) = request.stream_options {
            body["stream_options"] = v.clone();
        }
        body
    }
}

/// Convert one Chat Completions message into a Responses API `input` item.
///
/// Text-only messages keep the Chat-Completions-shaped `{role, content: "..."}`
/// object (byte-identical to the previous behavior). Messages that carry
/// `image_url` parts are converted to a typed message item whose content is a
/// list of `input_text` / `input_image` entries (Responses API `input_image`
/// takes a plain string `image_url`).
fn responses_input_item(m: &crate::types::chat::Message) -> serde_json::Value {
    use crate::types::chat::MessageContent;
    if let Some(MessageContent::Parts(parts)) = m.content.as_ref() {
        if parts.iter().any(|p| p.is_image()) {
            let role = if m.role == "assistant" {
                "assistant"
            } else {
                &m.role
            };
            let content: Vec<serde_json::Value> = parts
                .iter()
                .filter_map(|p| match p.kind() {
                    "text" => {
                        let ty = if m.role == "assistant" {
                            "output_text"
                        } else {
                            "input_text"
                        };
                        p.text()
                            .map(|t| serde_json::json!({ "type": ty, "text": t }))
                    }
                    "image_url" => p
                        .image_url()
                        .map(|u| serde_json::json!({ "type": "input_image", "image_url": u })),
                    _ => None,
                })
                .collect();
            return serde_json::json!({
                "type": "message",
                "role": role,
                "content": content,
            });
        }
    }
    serde_json::to_value(m).unwrap_or(serde_json::Value::Null)
}

#[async_trait]
impl Provider for AgrProvider {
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
        for _ in 0..total {
            let key = match self.keys.next_excluding(None, &excluded) {
                Ok(key) => key,
                Err(_) => break,
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match AgrCredential::parse(&key.key_value) {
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
                    excluded.push(key_id.clone());
                    last_status = e.http_status();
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
            "No Agent Router keys configured".into(),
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
        if total == 0 {
            return Err(GatewayError::NoAvailableKeys(
                "No Agent Router keys configured".into(),
            ));
        }
        for _ in 0..total {
            let key = match self.keys.next_excluding(None, &excluded) {
                Ok(key) => key,
                Err(_) => break,
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match AgrCredential::parse(&key.key_value) {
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
            match self.client.send_stream(body.clone(), &cred).await {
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
        let mut models = self.models_static();
        if let Some(pool) = &self.db {
            let custom = crate::db::list_custom_models(pool, constants::PROVIDER_ID).await;
            let prefix = constants::PROVIDER_ID;
            for cm in custom {
                let id = format!("{}/{}", prefix, cm.model_id);
                if models.iter().any(|m| m.id == id) {
                    continue;
                }
                models.push(Model {
                    id,
                    object: "model".to_string(),
                    owned_by: constants::PROVIDER_ID.to_string(),
                    context_length: Some(cm.ctx as u32),
                });
            }
        }
        Ok(models)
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
mod vision_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn image_message_converted_to_responses_message_item() {
        let m: crate::types::chat::Message = serde_json::from_value(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]
        }))
        .unwrap();
        let item = responses_input_item(&m);
        assert_eq!(
            item,
            json!({
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "see"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]
            })
        );
    }

    #[test]
    fn text_only_message_keeps_chat_shaped_object() {
        let m: crate::types::chat::Message =
            serde_json::from_value(json!({"role": "user", "content": "hello"})).unwrap();
        let item = responses_input_item(&m);
        assert_eq!(item["role"], json!("user"));
        assert_eq!(item["content"], json!("hello"));
        assert!(item.get("type").is_none());
    }
}
