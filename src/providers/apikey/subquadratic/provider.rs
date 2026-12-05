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

use super::auth::SubqCredential;
use super::client::SubqClient;
use super::constants;

/// Subquadratic provider — Responses API only (/v1/responses).
/// Only locks keys on 401 (dead credential). All other statuses retryable.
pub struct SubqProvider {
    metadata: ProviderMetadata,
    keys: KeyManager,
    client: SubqClient,
}

fn is_key_error(status: Option<u16>) -> bool {
    matches!(status, Some(401))
}

impl SubqProvider {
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
            keys: KeyManager::new_with_pool(keys, constants::PROVIDER_ID, Some((*db).clone())),
            client: SubqClient::new(),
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

    /// Build Responses API request body from chat completions request.
    ///
    /// The Responses API does NOT accept chat-completions messages verbatim:
    /// `input` is a list of typed items, `system`/`developer` must live in
    /// `instructions`, `tool` results become `function_call_output`, and
    /// assistant tool calls become `function_call` items.
    ///
    /// Two hard rules the upstream enforces, which a raw pass-through violates:
    /// - a raw `role:"tool"` item fails `input/N/role: must be equal to …`;
    /// - every `function_call` MUST be paired with a `function_call_output`
    ///   (`Missing function_call_output for call_id '…'`). So the pairing is
    ///   strict: we only emit a `function_call` whose call_id has a matching
    ///   `tool` message, and only emit a `function_call_output` for a call we
    ///   actually emitted. Orphans on either side are dropped, which keeps the
    ///   input well-formed even when the client history is incomplete.
    fn build_body(&self, request: &ChatCompletionRequest, stream: bool) -> serde_json::Value {
        use crate::types::chat::Message;
        use std::collections::HashSet;

        let model_name = request
            .model
            .strip_prefix("subq/")
            .unwrap_or(&request.model);

        let mut instructions: Vec<String> = Vec::new();

        // call_ids that have a tool result present in this request.
        let result_ids: HashSet<&str> = request
            .messages
            .iter()
            .filter(|m| m.role == "tool")
            .filter_map(|m| m.tool_call_id.as_deref())
            .filter(|s| !s.is_empty())
            .collect();

        // call_ids we actually emit as `function_call` (paired ones only).
        let mut emitted_calls: HashSet<String> = HashSet::new();
        // call_ids already emitted as `function_call_output` (dedupe repeats).
        let mut emitted_outputs: HashSet<String> = HashSet::new();
        let mut input: Vec<serde_json::Value> = Vec::new();

        let text_of = |m: &Message| m.content.clone().unwrap_or_default();

        for msg in &request.messages {
            match msg.role.as_str() {
                "system" | "developer" => {
                    let text = text_of(msg);
                    if !text.is_empty() {
                        instructions.push(text);
                    }
                }
                "tool" => {
                    // Only emit outputs for calls that were (or will be) emitted.
                    let cid = msg.tool_call_id.clone().unwrap_or_default();
                    if cid.is_empty() || !result_ids.contains(cid.as_str()) {
                        continue;
                    }
                    // One output per call_id — a repeated tool message would
                    // otherwise produce two outputs for the same call.
                    if !emitted_outputs.insert(cid.clone()) {
                        continue;
                    }
                    input.push(serde_json::json!({
                        "type": "function_call_output",
                        "call_id": cid,
                        "output": text_of(msg),
                    }));
                }
                "assistant" => {
                    // Emit tool calls ONLY when their output exists, so no
                    // function_call is ever left without a paired output.
                    if let Some(ref calls) = msg.tool_calls {
                        for call in calls {
                            if !result_ids.contains(call.id.as_str()) {
                                continue; // orphan call — skip to keep pairing valid
                            }
                            emitted_calls.insert(call.id.clone());
                            input.push(serde_json::json!({
                                "type": "function_call",
                                "call_id": call.id,
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            }));
                        }
                    }
                    let text = text_of(msg);
                    if !text.is_empty() {
                        input.push(serde_json::json!({
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": text }],
                        }));
                    }
                }
                _ => {
                    input.push(serde_json::json!({
                        "type": "message",
                        "role": "user",
                        "content": [{ "type": "input_text", "text": text_of(msg) }],
                    }));
                }
            }
        }

        // Drop any function_call_output whose function_call was not emitted
        // (e.g. a tool result with no preceding assistant call in this history).
        input.retain(|item| {
            item.get("type").and_then(|t| t.as_str()) != Some("function_call_output")
                || item
                    .get("call_id")
                    .and_then(|c| c.as_str())
                    .map(|c| emitted_calls.contains(c))
                    .unwrap_or(false)
        });

        if input.is_empty() {
            input.push(serde_json::json!({
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "..." }],
            }));
        }

        let mut body = serde_json::json!({
            "model": model_name,
            "input": input,
            "stream": stream,
            "max_output_tokens": request.max_tokens.unwrap_or(2048),
        });
        if !instructions.is_empty() {
            body["instructions"] = serde_json::json!(instructions.join("\n\n"));
        }
        if let Some(v) = request.temperature {
            body["temperature"] = serde_json::json!(v);
        }
        if let Some(v) = request.top_p {
            body["top_p"] = serde_json::json!(v);
        }
        // Responses API expects the FLAT tool shape:
        //   { type:"function", name, description, parameters }
        // (chat completions wraps in { function: {…} }).
        if let Some(ref tools) = request.tools {
            let flat: Vec<serde_json::Value> = tools
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "type": "function",
                        "name": t.function.name,
                        "description": t.function.description.clone().unwrap_or_default(),
                        "parameters": t.function.parameters.clone().unwrap_or_else(|| {
                            serde_json::json!({ "type": "object", "properties": {} })
                        }),
                    })
                })
                .collect();
            if !flat.is_empty() {
                body["tools"] = serde_json::Value::Array(flat);
            }
        }
        if let Some(ref v) = request.tool_choice {
            body["tool_choice"] = v.clone();
        }
        body
    }
}

#[async_trait]
impl Provider for SubqProvider {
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
            let cred = match SubqCredential::parse(&key.key_value) {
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
            "No Subquadratic keys configured".into(),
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
                "No Subquadratic keys configured".into(),
            ));
        }
        for _ in 0..total {
            let key = match self.keys.next_excluding(None, &excluded) {
                Ok(key) => key,
                Err(_) => break,
            };
            let key_id = key.id.clone();
            last_attempted_key_id = Some(key_id.clone());
            let cred = match SubqCredential::parse(&key.key_value) {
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
