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
    /// Runtime-only conversation ID for providers that need per-conversation
    /// serialization (e.g. freepi bridge `x-conversation-id`). Never serialized.
    /// Set by the dispatch layer from the gateway key ID so same-key requests
    /// are serialized by the upstream bridge, reducing 409 conflicts.
    #[serde(skip)]
    pub conversation_id: Option<String>,
}

// ── Multimodal message content ──

/// One OpenAI-style content part, preserved verbatim (including fields this
/// gateway does not interpret, e.g. `detail`, `image_url`, future part types).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentPart(pub serde_json::Value);

impl ContentPart {
    pub fn new(value: serde_json::Value) -> Self {
        Self(value)
    }

    /// The part's `type` discriminator (`"text"`, `"image_url"`, …).
    pub fn kind(&self) -> &str {
        self.0.get("type").and_then(|t| t.as_str()).unwrap_or("")
    }

    /// Text payload for `type == "text"` parts.
    pub fn text(&self) -> Option<&str> {
        self.0.get("text").and_then(|t| t.as_str())
    }

    /// Image URL for `image_url` parts. Accepts both the current OpenAI shape
    /// `{"image_url": {"url": "data:...", "detail": "auto"}}` and the legacy
    /// `{"image_url": "https://..."}` string form.
    pub fn image_url(&self) -> Option<&str> {
        match self.0.get("image_url") {
            Some(serde_json::Value::String(s)) => Some(s.as_str()),
            Some(serde_json::Value::Object(o)) => o.get("url").and_then(|u| u.as_str()),
            _ => None,
        }
    }

    pub fn is_image(&self) -> bool {
        self.kind() == "image_url" && self.image_url().is_some()
    }
}

/// Message content in the two OpenAI wire shapes: a plain string or an array
/// of content parts. Serialized untagged so `Text` keeps emitting a bare JSON
/// string (byte-identical to the pre-vision format) and `Parts` emits the array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Some only for the plain-string variant. `Parts` intentionally returns
    /// None so callers do not silently flatten away image parts.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            MessageContent::Text(s) => Some(s.as_str()),
            MessageContent::Parts(_) => None,
        }
    }

    /// Text-only view: the string, or the concatenation of text parts.
    pub fn text_lossy(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if let Some(t) = p.text() {
                        out.push_str(t);
                    }
                }
                out
            }
        }
    }

    pub fn has_images(&self) -> bool {
        match self {
            MessageContent::Text(_) => false,
            MessageContent::Parts(parts) => parts.iter().any(|p| p.is_image()),
        }
    }

    pub fn parts(&self) -> Option<&[ContentPart]> {
        match self {
            MessageContent::Text(_) => None,
            MessageContent::Parts(parts) => Some(parts.as_slice()),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            MessageContent::Text(s) => s.is_empty(),
            MessageContent::Parts(parts) => parts.is_empty(),
        }
    }

    /// Prepend a text prompt. For `Parts` the prompt becomes a new leading text
    /// part so existing image parts stay in place.
    pub fn prepend_text(&mut self, prefix: &str) {
        match self {
            MessageContent::Text(s) => {
                *s = format!("{}\n\n{}", prefix, s);
            }
            MessageContent::Parts(parts) => {
                parts.insert(
                    0,
                    ContentPart(serde_json::json!({"type": "text", "text": prefix})),
                );
            }
        }
    }

    /// Append a text prompt. For `Parts` a trailing text part is added; when the
    /// last part is already a text part its `text` field is extended.
    pub fn append_text(&mut self, suffix: &str) {
        match self {
            MessageContent::Text(s) => {
                s.push_str("\n\n");
                s.push_str(suffix);
            }
            MessageContent::Parts(parts) => {
                if let Some(last) = parts.last_mut() {
                    if last.kind() == "text" {
                        if let (Some(existing), Some(obj)) = (
                            last.0
                                .get("text")
                                .and_then(|t| t.as_str())
                                .map(String::from),
                            last.0.as_object_mut(),
                        ) {
                            obj.insert(
                                "text".to_string(),
                                serde_json::Value::String(format!("{}\n\n{}", existing, suffix)),
                            );
                            return;
                        }
                    }
                }
                parts.push(ContentPart(
                    serde_json::json!({"type": "text", "text": suffix}),
                ));
            }
        }
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}

impl std::fmt::Display for MessageContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text_lossy())
    }
}

// ── Message ──

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    /// Content can be null/missing when tool_calls is present.
    /// Serialized as `null` (not absent, not "") — some upstreams require the field present.
    /// Accepts both string and array form (OpenAI multimodal). Array parts are preserved verbatim.
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: Option<MessageContent>,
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

/// Deserialize `content` field — accepts string, array of parts, or null/missing.
///
/// - string → `MessageContent::Text`
/// - array  → `MessageContent::Parts` (every part preserved verbatim, including
///   `image_url` and any unknown part types)
/// - null/missing → `None`
/// - anything else → `None` (tolerant of malformed upstream payloads)
pub fn deserialize_message_content<'de, D>(
    deserializer: D,
) -> Result<Option<MessageContent>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(deserializer)?;
    match v {
        None => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(MessageContent::Text(s))),
        Some(serde_json::Value::Array(arr)) => Ok(Some(MessageContent::Parts(
            arr.into_iter().map(ContentPart).collect(),
        ))),
        Some(_) => Ok(None),
    }
}

/// Legacy helper retained for callers that still want the old flattening
/// behavior (concatenate text parts, drop images).
pub fn deserialize_content_string_or_array<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(deserialize_message_content(deserializer)?.map(|c| c.text_lossy()))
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

#[cfg(test)]
mod vision_content_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn deserialize_string_content_is_text_variant() {
        let msg: Message = serde_json::from_value(json!({
            "role": "user",
            "content": "hello"
        }))
        .unwrap();
        assert_eq!(msg.content, Some(MessageContent::Text("hello".into())));
        assert_eq!(msg.content.as_ref().unwrap().as_text(), Some("hello"));
        assert!(!msg.content.as_ref().unwrap().has_images());
        assert!(msg.content.as_ref().unwrap().parts().is_none());
    }

    #[test]
    fn deserialize_array_preserves_image_url_and_extra_fields() {
        let raw = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "what color?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "auto"}},
                {"type": "image_url", "image_url": "https://example.com/a.jpg"},
                {"type": "input_audio", "input_audio": {"data": "zzz", "format": "wav"}}
            ]
        });
        let msg: Message = serde_json::from_value(raw.clone()).unwrap();
        let content = msg.content.as_ref().unwrap();
        assert_eq!(
            content.as_text(),
            None,
            "Parts must not flatten to a string"
        );
        assert_eq!(content.text_lossy(), "what color?");
        assert!(content.has_images());
        let parts = content.parts().unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].kind(), "text");
        assert_eq!(parts[0].text(), Some("what color?"));
        assert_eq!(parts[1].kind(), "image_url");
        assert!(parts[1].is_image());
        assert_eq!(parts[1].image_url(), Some("data:image/png;base64,AAAA"));
        assert_eq!(parts[1].0["image_url"]["detail"], json!("auto"));
        assert_eq!(parts[2].image_url(), Some("https://example.com/a.jpg"));
        assert_eq!(parts[3].kind(), "input_audio");
        // Serialization round-trips the exact original array.
        let back = serde_json::to_value(&msg).unwrap();
        assert_eq!(back, raw);
    }

    #[test]
    fn serialize_roundtrip_string_stays_plain_string() {
        let msg = Message {
            role: "user".into(),
            content: Some("hi".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        };
        let v = serde_json::to_value(&msg).unwrap();
        assert_eq!(v["content"], json!("hi"));
        assert!(v.get("content").unwrap().is_string());
    }

    #[test]
    fn serialize_parts_is_openai_array_shape() {
        let msg = Message {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart(json!({"type": "text", "text": "see"})),
                ContentPart(json!({
                    "type": "image_url",
                    "image_url": {"url": "https://x/y.png", "detail": "high"}
                })),
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        };
        let v = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            v["content"],
            json!([
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "https://x/y.png", "detail": "high"}}
            ])
        );
    }

    #[test]
    fn null_content_is_none() {
        let msg: Message =
            serde_json::from_value(json!({"role": "assistant", "content": null})).unwrap();
        assert!(msg.content.is_none());
    }

    #[test]
    fn prepend_and_append_keep_parts() {
        let mut c = MessageContent::Parts(vec![ContentPart(
            json!({"type": "image_url", "image_url": {"url": "https://x/y.png"}}),
        )]);
        c.prepend_text("SYS");
        c.append_text("TAIL");
        let parts = c.parts().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].text(), Some("SYS"));
        assert!(parts[1].is_image());
        assert_eq!(parts[2].text(), Some("TAIL"));
    }
}
