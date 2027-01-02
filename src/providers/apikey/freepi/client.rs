use crate::error::GatewayError;
use crate::types::chat::{
    ChatCompletionChunk, ChatCompletionResponse, Choice, ChunkChoice, Delta, Message, ToolCall,
    Usage,
};

use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde_json::Value;

use super::auth::FrpCredential;
use super::constants;

/// The model alias the client asked for, taken from the outgoing body.
///
/// freepi echoes an **internal** model name back, not the alias:
/// `deepseek-v4.1-flash` → `deepseek-ai/deepseek-v41-flash-1017`, and
/// `glm-5.3-flash` → `glm5.3flash`. Forwarding that verbatim leaks the upstream
/// catalogue naming to our clients, so responses are normalised to the requested
/// alias.
fn requested_model(body: &Value) -> String {
    body.get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("frp")
        .to_string()
}

pub struct FrpClient {
    http: Client,
    base_url: String,
}

impl FrpClient {
    pub fn new() -> Self {
        Self::with_base_url(constants::BASE_URL)
    }

    pub(super) fn with_base_url(base_url: impl Into<String>) -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(
                    constants::DEFAULT_TIMEOUT_SECS,
                ))
                .build()
                .expect("Failed to build HTTP client"),
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }

    fn headers(
        &self,
        builder: reqwest::RequestBuilder,
        cred: &FrpCredential,
        conversation_id: Option<&str>,
    ) -> reqwest::RequestBuilder {
        let builder = builder
            .header("Authorization", format!("Bearer {}", cred.api_key))
            .header("Content-Type", "application/json")
            .header("User-Agent", constants::USER_AGENT);
        // Serialization hint for the freepi bridge: requests sharing this ID are
        // queued instead of racing to a 409 conversation conflict. Only sent
        // when we actually have one; omitting it lets the bridge treat every
        // request as its own conversation (all concurrent).
        match conversation_id {
            Some(id) if !id.is_empty() => builder.header("x-conversation-id", id),
            _ => builder,
        }
    }

    pub async fn send_collect(
        &self,
        body: Value,
        cred: &FrpCredential,
        conversation_id: Option<&str>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let response = self
            .headers(self.http.post(&url), cred, conversation_id)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("freepi HTTP: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let text = response.text().await.unwrap_or_default();
            return Err(GatewayError::ProviderHttpError {
                status,
                body: text,
                provider: constants::PROVIDER_ID.into(),
                key_id: None,
            });
        }

        let json: Value = response
            .json()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("freepi parse: {}", e)))?;

        let choice = json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .cloned()
            .unwrap_or_default();

        let message = choice.get("message").cloned().unwrap_or_default();
        let content = message
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());
        let reasoning_content = message
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());

        let usage = Self::parse_usage(json.get("usage"));

        Ok(ChatCompletionResponse {
            id: json
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("frp-unknown")
                .to_string(),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            // Normalise to the requested alias (upstream echoes internal names).
            model: requested_model(&body),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content: content.map(Into::into),
                    tool_calls: message
                        .get("tool_calls")
                        .and_then(|v| serde_json::from_value::<Vec<ToolCall>>(v.clone()).ok()),
                    tool_call_id: None,
                    name: None,
                    reasoning_content,
                },
                finish_reason: choice
                    .get("finish_reason")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or(Some("stop".to_string())),
            }],
            usage: usage.or(Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            })),
        })
    }

    pub async fn send_stream(
        &self,
        body: Value,
        cred: &FrpCredential,
        conversation_id: Option<&str>,
    ) -> Result<BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>, GatewayError> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let response = self
            .headers(self.http.post(&url), cred, conversation_id)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("freepi HTTP: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let text = response.text().await.unwrap_or_default();
            return Err(GatewayError::ProviderHttpError {
                status,
                body: text,
                provider: constants::PROVIDER_ID.into(),
                key_id: None,
            });
        }

        let model = requested_model(&body);
        let upstream = response.bytes_stream();

        let parsed = async_stream::try_stream! {
            let mut buffer = String::new();
            let mut collected_usage: Option<Usage> = None;
            let first_chunk_timeout =
                std::time::Duration::from_secs(constants::STREAM_FIRST_CHUNK_TIMEOUT_SECS);
            let stall_timeout =
                std::time::Duration::from_secs(constants::STREAM_STALL_TIMEOUT_SECS);
            let mut first = true;
            futures::pin_mut!(upstream);
            loop {
                let wait = if first { first_chunk_timeout } else { stall_timeout };
                first = false;
                let next = tokio::time::timeout(wait, upstream.next())
                    .await
                    .map_err(|_| {
                        GatewayError::ProviderError(format!(
                            "freepi stream timeout: {}s",
                            wait.as_secs()
                        ))
                    })?;
                let Some(maybe_bytes) = next else { break };
                let bytes = maybe_bytes
                    .map_err(|e| GatewayError::ProviderError(format!("freepi stream read: {}", e)))?;
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(frame_end) = buffer.find("\n\n") {
                    let frame = buffer[..frame_end].to_string();
                    buffer = buffer[frame_end + 2..].to_string();
                    for line in frame.lines() {
                        let Some(data) = line.trim().strip_prefix("data:") else { continue };
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" { continue; }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if let Some(chunk) = Self::parse_chunk(&v, &model, &mut collected_usage) {
                                yield chunk;
                            }
                        }
                    }
                }
            }
            // Upstream sends usage in a terminal choices:[] chunk (captured by
            // parse_chunk but not yielded). Flush it so usage tracking keeps counts.
            if let Some(u) = collected_usage.take() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-frp-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.to_string(),
                    choices: vec![],
                    usage: Some(u),
                };
            }
        };
        Ok(parsed.boxed())
    }

    fn parse_usage(u: Option<&Value>) -> Option<Usage> {
        let u = u.filter(|u| !u.is_null())?;
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
            completion_tokens: u
                .get("completion_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as u32,
            total_tokens: u.get("total_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
        })
    }

    fn parse_chunk(
        v: &Value,
        model: &str,
        usage: &mut Option<Usage>,
    ) -> Option<ChatCompletionChunk> {
        let choices = v
            .get("choices")
            .and_then(|c| c.as_array())
            .cloned()
            .unwrap_or_default();
        if choices.is_empty() {
            if usage.is_none() {
                if let Some(u) = Self::parse_usage(v.get("usage")) {
                    *usage = Some(u);
                }
            }
            return None;
        }
        let choice = &choices[0];
        let idx = choice.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
        let delta = choice.get("delta").cloned().unwrap_or_default();

        let content = delta
            .get("content")
            .and_then(|c| c.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());
        let reasoning_content = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(|c| c.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());
        let finish = choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .map(|s| s.to_string());

        let tool_calls = delta.get("tool_calls").and_then(|tc| {
            serde_json::from_value::<Vec<crate::types::chat::ChunkToolCall>>(tc.clone()).ok()
        });

        if usage.is_none() {
            if let Some(u) = Self::parse_usage(v.get("usage")) {
                *usage = Some(u);
            }
        }

        let has_content = content.is_some();
        let has_finish = finish.is_some();
        let has_tool_calls = tool_calls.is_some();
        let has_reasoning = reasoning_content.is_some();
        if !has_content && !has_finish && !has_tool_calls && !has_reasoning {
            return None;
        }

        Some(ChatCompletionChunk {
            id: format!("chatcmpl-frp-{}", chrono::Utc::now().timestamp()),
            object: "chat.completion.chunk".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: idx,
                delta: Delta {
                    role: None,
                    content,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason: finish,
            }],
            usage: usage.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_is_normalised_to_requested_alias() {
        // Upstream would echo `deepseek-ai/deepseek-v41-flash-1017`; we must not.
        let body = json!({"model": "deepseek-v4.1-flash"});
        assert_eq!(requested_model(&body), "deepseek-v4.1-flash");
        let body = json!({"model": "glm-5.3-flash"});
        assert_eq!(requested_model(&body), "glm-5.3-flash");
    }

    #[test]
    fn usage_null_does_not_zero_out_later_counts() {
        // `"usage": null` in an intermediate chunk must not latch `Some(0/0)`.
        let mut usage: Option<Usage> = None;
        let mid = json!({"choices": [{"index":0,"delta":{"content":"hi"},"finish_reason":null}],
                         "usage": null});
        assert!(FrpClient::parse_chunk(&mid, "m", &mut usage).is_some());
        assert!(usage.is_none(), "null usage must not be recorded");
        let end = json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}});
        assert!(FrpClient::parse_chunk(&end, "m", &mut usage).is_none());
        let u = usage.expect("terminal usage captured");
        assert_eq!(
            (u.prompt_tokens, u.completion_tokens, u.total_tokens),
            (5, 7, 12)
        );
    }

    #[test]
    fn reasoning_only_chunk_is_emitted() {
        let mut usage = None;
        let c = json!({"choices": [{"index":0,"delta":{"reasoning_content":"thinking..."},"finish_reason":null}]});
        let chunk = FrpClient::parse_chunk(&c, "m", &mut usage).expect("reasoning chunk kept");
        assert_eq!(
            chunk.choices[0].delta.reasoning_content.as_deref(),
            Some("thinking...")
        );
        assert!(chunk.choices[0].delta.content.is_none());
    }
}
