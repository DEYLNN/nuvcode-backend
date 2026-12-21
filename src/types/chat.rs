use serde::{Deserialize, Serialize};

// ── Request types ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// OpenAI-compatible streaming options, e.g. {"include_usage": true}
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    /// Tool definitions the model may call
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Tool choice control: "auto", "none", "required", or {"type":"function","function":{"name":"..."}}
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Runtime-only identity masking for workspace node routes. Never part of the
    /// wire format: `#[serde(skip)]` keeps it out of the upstream body, and it is
    /// only populated by the `<node>/<alias>` path. `None` = behave as before.
    #[serde(skip)]
    pub mask: Option<crate::api::chat::node_mask::MaskProfile>,
    /// Correlates temporary, metadata-only Devora Node 1 response diagnostics.
    /// Never serialized; `None` leaves all providers and routes unchanged.
    #[serde(skip)]
    pub devora_debug_id: Option<String>,
}

// ── Message ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    /// Content can be null/missing when tool_calls is present.
    /// Serialized as `null` (not absent, not "") — some upstreams require the field present.
    /// Accepts both string and array form (OpenAI multimodal). Array text parts are flattened to a single string.
    #[serde(default, deserialize_with = "deserialize_content_string_or_array")]
    pub content: Option<String>,
    /// Reasoning content placeholder — injected for thinking-mode models (deepseek, kimi)
    /// Signals upstream API to separate thinking from visible content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls made by the assistant (in assistant-role messages)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// ID of the tool call this result responds to (in tool-role messages)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional name field (tool result messages)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

// ── Tool call (non-streaming, full object) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    #[serde(default = "default_tool_call_type")]
    pub type_: String,
    pub function: ToolCallFunction,
}

fn default_tool_call_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

// ── Tool call (streaming chunk — different shape, index-based) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkToolCall {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<ChunkToolCallFunction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// ── Tool definitions (sent in request) ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    #[serde(default = "default_tool_call_type")]
    pub type_: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

// ── Non-streaming response types ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    #[serde(deserialize_with = "deserialize_created_f64_to_u64")]
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

// ── Streaming types ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    #[serde(deserialize_with = "deserialize_created_f64_to_u64")]
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    /// Some providers send final streaming usage when stream_options.include_usage=true
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// DeepSeek/GLM reasoning content (thinking before final answer)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls in streaming chunks (index-based, incremental)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChunkToolCall>>,
}

/// Deserialize `created` field — some providers send float (e.g. 1790385979.868)
/// but we store as u64. Truncate to integer.
pub fn deserialize_created_f64_to_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let v = serde_json::Value::deserialize(deserializer)?;
    match v {
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok(u)
            } else if let Some(f) = n.as_f64() {
                Ok(f as u64)
            } else {
                Ok(0)
            }
        }
        serde_json::Value::String(s) => Ok(s.parse::<u64>().unwrap_or(0)),
        _ => Ok(0),
    }
}

/// Deserialize `content` field — accepts both string and array form.
/// Array form: `[{"type":"text","text":"hello"},{"type":"text","text":" world"}]` → `"hello world"`
/// Non-text parts (image_url, etc.) are ignored — only text parts are concatenated.
/// String form: `"hello"` → `"hello"`
/// Null/missing: `None`
pub fn deserialize_content_string_or_array<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(deserializer)?;
    match v {
        None => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s)),
        Some(serde_json::Value::Array(arr)) => {
            let mut parts = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(t) = item.get("type").and_then(|t| t.as_str()) {
                    if t == "text" {
                        if let Some(text) = item.get("text").and_then(|t| t.as_str()) {
                            parts.push(text.to_string());
                        }
                    }
                    // Non-text parts (image_url, input_audio, etc.) silently dropped.
                    // ponytail: multimodal forwarding not supported — add when upstream supports it.
                }
            }
            if parts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(parts.join("")))
            }
        }
        Some(_) => Ok(None),
    }
}

/// Deserialize `created` field as Option<u64> — handles float from some providers.
pub fn deserialize_created_option_f64_to_u64<'de, D>(
    deserializer: D,
) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let v = Option::<serde_json::Value>::deserialize(deserializer)?;
    match v {
        None => Ok(None),
        Some(serde_json::Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Ok(Some(u))
            } else if let Some(f) = n.as_f64() {
                Ok(Some(f as u64))
            } else {
                Ok(Some(0))
            }
        }
        Some(serde_json::Value::String(s)) => Ok(Some(s.parse::<u64>().unwrap_or(0))),
        _ => Ok(Some(0)),
    }
}
