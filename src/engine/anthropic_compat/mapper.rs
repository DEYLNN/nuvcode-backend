use std::sync::Arc;

use crate::engine::anthropic_compat::config::AnthropicConfig;
use crate::engine::anthropic_compat::types::*;
use crate::error::GatewayError;
use crate::providers::spec::MaxTokensField;
use crate::services::thinking_filter;
use crate::types::chat::*;
use crate::types::model::Model;

/// Mapper: OpenAI ChatCompletion ↔ Claude /v1/messages
#[derive(Clone)]
pub struct Mapper {
    config: Arc<AnthropicConfig>,
}

impl Mapper {
    pub fn new(config: Arc<AnthropicConfig>) -> Self {
        Self { config }
    }

    /// Filter content using the resolved model_id from upstream response.
    /// No-op when the model has no `thinking_tags` configured.
    fn filter_thinking_for(&self, model_id: &str, content: &str) -> String {
        let tags = self
            .config
            .models
            .iter()
            .find(|m| m.id == model_id)
            .and_then(|m| m.thinking_tags.as_ref());
        match tags {
            Some(t) => thinking_filter::strip_with_strings(content, t),
            None => content.to_string(),
        }
    }

    pub fn to_provider_request(&self, gw: &ChatCompletionRequest) -> AnthropicRequest {
        let model = gw
            .model
            .strip_prefix(&format!("{}/", self.config.model_prefix))
            .unwrap_or(&gw.model)
            .to_string();

        // Extract system messages
        let (system_msgs, msgs): (Vec<&Message>, Vec<&Message>) =
            gw.messages.iter().partition(|m| m.role == "system");

        let system: Option<Vec<SystemBlock>> = if system_msgs.is_empty() {
            None
        } else {
            Some(
                system_msgs
                    .iter()
                    .map(|m| SystemBlock {
                        type_: "text".into(),
                        text: m
                            .content
                            .as_ref()
                            .map(|c| c.text_lossy())
                            .unwrap_or_default(),
                        cache_control: None,
                    })
                    .collect(),
            )
        };

        let quirks = &self.config.quirks;
        let (max_tokens, _) = match quirks.max_tokens_field {
            MaxTokensField::MaxTokens => (gw.max_tokens.or(Some(16384)), None::<u32>),
            MaxTokensField::MaxCompletionTokens => (gw.max_tokens.or(Some(16384)), None),
        };

        let messages: Vec<AnthropicMessage> = msgs
            .iter()
            .filter_map(|m| {
                let role = if m.role == "assistant" {
                    "assistant"
                } else {
                    "user"
                };
                let mut content = Vec::new();

                // Text content — skip for tool role (content goes inside tool_result)
                if m.role != "tool" {
                    if let Some(mc) = &m.content {
                        push_anthropic_content(&mut content, mc);
                    }
                }

                // Tool calls (assistant → tool_use)
                if let Some(tcs) = &m.tool_calls {
                    for tc in tcs {
                        content.push(ContentBlock::ToolUse {
                            id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            input: serde_json::from_str(&tc.function.arguments)
                                .unwrap_or(serde_json::Value::Null),
                        });
                    }
                }

                // Tool result (tool → tool_result)
                if m.role == "tool" {
                    let content_str = m
                        .content
                        .as_ref()
                        .map(|c| c.text_lossy())
                        .unwrap_or_default();
                    let tool_content = if self.config.quirks.string_tool_result {
                        serde_json::Value::String(content_str)
                    } else {
                        serde_json::json!([{"type": "text", "text": content_str}])
                    };
                    content.push(ContentBlock::ToolResult {
                        tool_use_id: m.tool_call_id.clone().unwrap_or_default(),
                        content: tool_content,
                        is_error: None,
                    });
                }

                // Skip messages with empty content — Anthropic/StepFun reject
                if content.is_empty() {
                    return None;
                }

                Some(AnthropicMessage {
                    role: role.into(),
                    content,
                })
            })
            .collect();

        // Tools
        let tools = gw.tools.as_ref().map(|ts| {
            ts.iter()
                .map(|t| AnthropicTool {
                    name: t.function.name.clone(),
                    description: t.function.description.clone(),
                    input_schema: t.function.parameters.clone(),
                })
                .collect()
        });

        // Tool choice — convert OpenAI format to Anthropic format.
        // OpenAI: "auto" | "none" | "required" | {type:"function",function:{name}}
        // Anthropic: {type:"auto"|"any"|"tool"|"none", name?}
        let tool_choice: Option<serde_json::Value> = gw.tool_choice.as_ref().map(|tc| {
            match tc {
                serde_json::Value::String(s) => {
                    if s == "required" {
                        serde_json::json!({"type": "any"})
                    } else {
                        serde_json::json!({"type": s}) // "auto" or "none"
                    }
                }
                serde_json::Value::Object(m) => {
                    // OpenAI: {type:"function", function:{name}}
                    if let Some(name) = m
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                    {
                        serde_json::json!({"type": "tool", "name": name})
                    } else if let Some(t) = m.get("type").and_then(|t| t.as_str()) {
                        // Already Anthropic format — validate
                        match t {
                            "auto" | "any" | "tool" | "none" => tc.clone(),
                            _ => serde_json::json!({"type": "auto"}),
                        }
                    } else {
                        serde_json::json!({"type": "auto"})
                    }
                }
                _ => serde_json::json!({"type": "auto"}),
            }
        });

        // Thinking
        let thinking = None; // could map from reasoning_effort later

        AnthropicRequest {
            model,
            max_tokens,
            temperature: quirks
                .force_temperature
                .or(gw.temperature)
                .or(quirks.default_temperature),
            stream: gw.stream.unwrap_or(false),
            system,
            messages,
            tools,
            tool_choice,
            thinking,
        }
    }

    pub fn to_gateway_response(&self, resp: &AnthropicResponse) -> ChatCompletionResponse {
        let mut content = String::new();
        let mut tool_calls = Vec::new();

        for block in &resp.content {
            match block {
                ResponseContentBlock::Text { text } => content.push_str(text),
                ResponseContentBlock::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCall {
                        id: id.clone(),
                        type_: "function".into(),
                        function: ToolCallFunction {
                            name: name.clone(),
                            arguments: serde_json::to_string(input).unwrap_or_default(),
                        },
                    });
                }
                ResponseContentBlock::Thinking { .. } => {
                    // thinking block — skip, not mapped to OpenAI output
                }
            }
        }

        let finish_reason = resp
            .stop_reason
            .as_deref()
            .map(|r| match r {
                "end_turn" => "stop",
                "max_tokens" => "length",
                "tool_use" => "tool_calls",
                "stop_sequence" => "stop",
                _ => "stop",
            })
            .map(String::from);

        let usage = resp.usage.as_ref().map(|u| Usage {
            prompt_tokens: u.input_tokens
                + u.cache_creation_input_tokens
                + u.cache_read_input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.input_tokens
                + u.output_tokens
                + u.cache_creation_input_tokens
                + u.cache_read_input_tokens,
        });

        let content = self.filter_thinking_for(&resp.model, &content);

        ChatCompletionResponse {
            id: resp.id.clone(),
            object: "chat.completion".into(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model: format!("{}/{}", self.config.model_prefix, resp.model),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content: if content.is_empty() {
                        None
                    } else {
                        Some(content.into())
                    },
                    reasoning_content: None,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    tool_call_id: None,
                    name: None,
                },
                finish_reason,
            }],
            usage,
        }
    }

    pub fn parse_stream_event(&self, line: &str) -> Result<AnthropicStreamEvent, GatewayError> {
        // Skip event: lines (Anthropic SSE format metadata — e.g. event: content_block_delta)
        // MiniMax Anthropic endpoint sends these; missing handler breaks the stream.
        if line.trim_start().starts_with("event:") {
            return Ok(AnthropicStreamEvent::Ping);
        }

        // Tolerant: accept both "data: {...}" and "data:{...}" (no space after colon)
        let data = line
            .trim_start()
            .strip_prefix("data:")
            .map(|s| if s.starts_with(' ') { &s[1..] } else { s })
            .ok_or_else(|| GatewayError::ProviderError("SSE line not a data frame".into()))?
            .trim();

        if data == "[DONE]" || data.trim().is_empty() {
            return Err(GatewayError::ProviderError("Stream done".into()));
        }

        let event_type = serde_json::from_str::<serde_json::Value>(data)
            .map_err(|e| GatewayError::ProviderError(format!("Parse error: {}", e)))?
            .get("type")
            .and_then(|v| v.as_str())
            .map(String::from)
            .ok_or_else(|| GatewayError::ProviderError("Missing type field in SSE".into()))?;

        match event_type.as_str() {
            "message_start" => {
                let e: MessageStartEvent = serde_json::from_str(data).map_err(|e| {
                    GatewayError::ProviderError(format!("Parse message_start: {}", e))
                })?;
                Ok(AnthropicStreamEvent::MessageStart(e))
            }
            "content_block_start" => {
                let e: ContentBlockStartEvent = serde_json::from_str(data).map_err(|e| {
                    GatewayError::ProviderError(format!("Parse content_block_start: {}", e))
                })?;
                Ok(AnthropicStreamEvent::ContentBlockStart(e))
            }
            "content_block_delta" => {
                let e: ContentBlockDeltaEvent = serde_json::from_str(data).map_err(|e| {
                    GatewayError::ProviderError(format!("Parse content_block_delta: {}", e))
                })?;
                Ok(AnthropicStreamEvent::ContentBlockDelta(e))
            }
            "content_block_stop" => {
                let e: ContentBlockStopEvent = serde_json::from_str(data).map_err(|e| {
                    GatewayError::ProviderError(format!("Parse content_block_stop: {}", e))
                })?;
                Ok(AnthropicStreamEvent::ContentBlockStop(e))
            }
            "message_delta" => {
                let e: MessageDeltaEvent = serde_json::from_str(data).map_err(|e| {
                    GatewayError::ProviderError(format!("Parse message_delta: {}", e))
                })?;
                Ok(AnthropicStreamEvent::MessageDelta(e))
            }
            "message_stop" => Ok(AnthropicStreamEvent::MessageStop),
            "ping" => Ok(AnthropicStreamEvent::Ping),
            _ => {
                tracing::debug!("[anthropic] unknown SSE event: {}", event_type);
                Ok(AnthropicStreamEvent::Ping)
            }
        }
    }

    /// Convert a parsed Anthropic stream event to OpenAI chunk(s)
    pub fn to_gateway_chunks(
        &self,
        event: &AnthropicStreamEvent,
        state: &mut StreamState,
    ) -> Vec<ChatCompletionChunk> {
        let mut chunks = Vec::new();
        match event {
            AnthropicStreamEvent::MessageStart(e) => {
                state.message_id = e.message.id.clone();
                state.model = e.message.model.clone();
                chunks.push(self._make_chunk(
                    state,
                    Delta {
                        role: Some("assistant".into()),
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    None,
                ));
            }
            AnthropicStreamEvent::ContentBlockStart(e) => {
                match &e.content_block {
                    ResponseContentBlock::Text { text } => {
                        state.text_block_index = Some(e.index);
                        state.text_buffer.push_str(text);
                    }
                    ResponseContentBlock::ToolUse { id, name, .. } => {
                        let idx = state.tool_call_index;
                        state.tool_call_index += 1;
                        chunks.push(self._make_chunk(
                            state,
                            Delta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ChunkToolCall {
                                    index: idx,
                                    id: Some(id.clone()),
                                    type_: Some("function".into()),
                                    function: Some(ChunkToolCallFunction {
                                        name: Some(name.clone()),
                                        arguments: None,
                                    }),
                                }]),
                            },
                            None,
                        ));
                        state.pending_tool_calls.insert(e.index, idx);
                    }
                    ResponseContentBlock::Thinking { .. } => {
                        // thinking block — skip, reasoning not exposed to OpenAI output
                    }
                }
            }
            AnthropicStreamEvent::ContentBlockDelta(e) => {
                match &e.delta {
                    ContentDelta::TextDelta { text } => {
                        state.text_buffer.push_str(text);
                    }
                    ContentDelta::InputJsonDelta { partial_json } => {
                        if let Some(tc_idx) = state.pending_tool_calls.get(&e.index) {
                            chunks.push(self._make_chunk(
                                state,
                                Delta {
                                    role: None,
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: Some(vec![ChunkToolCall {
                                        index: *tc_idx,
                                        id: None,
                                        type_: None,
                                        function: Some(ChunkToolCallFunction {
                                            name: None,
                                            arguments: Some(partial_json.clone()),
                                        }),
                                    }]),
                                },
                                None,
                            ));
                        }
                    }
                    ContentDelta::ThinkingDelta { .. } => {
                        // thinking delta — skip, reasoning not exposed
                    }
                    ContentDelta::SignatureDelta { .. } => {
                        // signature_delta = thinking signature, no-op for OpenAI output
                    }
                }
            }
            AnthropicStreamEvent::ContentBlockStop(e) => {
                if state.text_block_index == Some(e.index) {
                    let filtered = self.filter_thinking_for(&state.model, &state.text_buffer);
                    if !filtered.is_empty() {
                        chunks.push(self._make_chunk(
                            state,
                            Delta {
                                role: None,
                                content: Some(filtered),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            None,
                        ));
                    }
                    state.text_buffer.clear();
                    state.text_block_index = None;
                }
            }
            AnthropicStreamEvent::MessageDelta(e) => {
                let fr = e
                    .delta
                    .stop_reason
                    .as_deref()
                    .map(|r| match r {
                        "end_turn" => "stop",
                        "max_tokens" => "length",
                        "tool_use" => "tool_calls",
                        "stop_sequence" => "stop",
                        _ => "stop",
                    })
                    .map(String::from);

                let has_stop = fr.is_some();
                let usage = e.usage.as_ref().map(|u| Usage {
                    prompt_tokens: u.input_tokens
                        + u.cache_creation_input_tokens
                        + u.cache_read_input_tokens,
                    completion_tokens: u.output_tokens,
                    total_tokens: u.input_tokens
                        + u.output_tokens
                        + u.cache_creation_input_tokens
                        + u.cache_read_input_tokens,
                });

                chunks.push(ChatCompletionChunk {
                    id: format!("chatcmpl-{}", state.message_id),
                    object: "chat.completion.chunk".into(),
                    created: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                    model: state.model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: fr,
                    }],
                    usage,
                });

                // message_delta with stop_reason = final chunk — prevent message_stop duplicate
                if has_stop {
                    state.finish_sent = true;
                }
            }
            AnthropicStreamEvent::MessageStop => {
                if !state.finish_sent {
                    chunks.push(self._make_chunk(
                        state,
                        Delta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        Some("stop".into()),
                    ));
                    state.finish_sent = true;
                }
            }
            AnthropicStreamEvent::Ping => {}
        }
        chunks
    }

    fn _make_chunk(
        &self,
        state: &StreamState,
        delta: Delta,
        finish_reason: Option<String>,
    ) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: format!("chatcmpl-{}", state.message_id),
            object: "chat.completion.chunk".into(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model: state.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage: None,
        }
    }

    pub fn models_static(&self) -> Vec<Model> {
        self.config
            .models
            .iter()
            .map(|m| Model {
                id: format!("{}/{}", self.config.model_prefix, m.id),
                object: "model".to_string(),
                owned_by: self.config.provider_name.to_string(),
                context_length: Some(m.context_length),
            })
            .collect()
    }
}

/// Streaming state for Anthropic → OpenAI chunk conversion
pub struct StreamState {
    pub message_id: String,
    pub model: String,
    pub tool_call_index: u32,
    pub text_block_index: Option<u32>,
    pub text_buffer: String,
    pub pending_tool_calls: std::collections::HashMap<u32, u32>,
    pub finish_sent: bool,
}

impl StreamState {
    pub fn new() -> Self {
        Self {
            message_id: String::new(),
            model: String::new(),
            tool_call_index: 0,
            text_block_index: None,
            text_buffer: String::new(),
            pending_tool_calls: std::collections::HashMap::new(),
            finish_sent: false,
        }
    }
}

/// Translate OpenAI multimodal content into Anthropic content blocks.
/// Text parts → `Text`, `image_url` parts → `Image` with either a base64 or a
/// URL source. Unknown part kinds are skipped (Anthropic has no equivalent).
fn push_anthropic_content(blocks: &mut Vec<ContentBlock>, content: &MessageContent) {
    match content {
        MessageContent::Text(s) => {
            if !s.is_empty() {
                blocks.push(ContentBlock::Text { text: s.clone() });
            }
        }
        MessageContent::Parts(parts) => {
            for part in parts {
                match part.kind() {
                    "text" => {
                        if let Some(t) = part.text() {
                            if !t.is_empty() {
                                blocks.push(ContentBlock::Text {
                                    text: t.to_string(),
                                });
                            }
                        }
                    }
                    "image_url" => {
                        if let Some(url) = part.image_url() {
                            if let Some(src) = image_source_from_url(url) {
                                blocks.push(ContentBlock::Image { source: src });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Build an Anthropic `ImageSource` from an OpenAI image URL.
/// - `data:<mime>;base64,<b64>` → `{"type":"base64","media_type":<mime>,"data":<b64>}`
/// - `http(s)://…` → `{"type":"url","url":"…"}`
/// - anything else is treated as raw base64 data with a `image/png` default
///   media type (best effort; no prefix means we cannot know the type).
fn image_source_from_url(url: &str) -> Option<ImageSource> {
    if url.is_empty() {
        return None;
    }
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',')?;
        let media_type = meta.split(';').next().unwrap_or("image/png").to_string();
        let media_type = if media_type.is_empty() {
            "image/png".to_string()
        } else {
            media_type
        };
        return Some(ImageSource {
            type_: "base64".to_string(),
            media_type: Some(media_type),
            data: Some(data.to_string()),
            url: None,
        });
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Some(ImageSource {
            type_: "url".to_string(),
            media_type: None,
            data: None,
            url: Some(url.to_string()),
        });
    }
    // No data: prefix → assume raw base64 payload.
    Some(ImageSource {
        type_: "base64".to_string(),
        media_type: Some("image/png".to_string()),
        data: Some(url.to_string()),
        url: None,
    })
}

#[cfg(test)]
mod vision_tests {
    use super::*;
    use serde_json::json;

    fn mapper() -> Mapper {
        let config = AnthropicConfig {
            provider_id: "anth".into(),
            provider_name: "Anth".into(),
            model_prefix: "anth".into(),
            base_url: "https://example.invalid".into(),
            validate_url: "https://example.invalid".into(),
            category: "apikey".into(),
            color: "#000".into(),
            icon_name: "x".into(),
            default_timeout_secs: 120,
            stream_first_chunk_timeout_secs: 200,
            stream_stall_timeout_secs: 360,
            models: vec![],
            quirks: Default::default(),
        };
        Mapper::new(std::sync::Arc::new(config))
    }

    fn request(content: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "anth/claude-x",
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap()
    }

    #[test]
    fn data_url_becomes_base64_image_source() {
        let req = request(json!([
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
        ]));
        let out = mapper().to_provider_request(&req);
        let blocks = &out.messages[0].content;
        assert_eq!(blocks.len(), 2);
        match &blocks[1] {
            ContentBlock::Image { source } => {
                assert_eq!(source.type_, "base64");
                assert_eq!(source.media_type.as_deref(), Some("image/jpeg"));
                assert_eq!(source.data.as_deref(), Some("QUJD"));
                assert!(source.url.is_none());
            }
            other => panic!("expected image block, got {:?}", other),
        }
        let v = serde_json::to_value(blocks).unwrap();
        assert_eq!(
            v[1],
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}})
        );
    }

    #[test]
    fn http_url_becomes_url_image_source() {
        let req = request(json!([
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
        ]));
        let out = mapper().to_provider_request(&req);
        let v = serde_json::to_value(&out.messages[0].content).unwrap();
        assert_eq!(
            v[1],
            json!({"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}})
        );
    }

    #[test]
    fn unknown_parts_are_skipped_for_anthropic() {
        let req = request(json!([
            {"type": "text", "text": "hi"},
            {"type": "input_audio", "input_audio": {"data": "zz", "format": "wav"}}
        ]));
        let out = mapper().to_provider_request(&req);
        assert_eq!(out.messages[0].content.len(), 1);
        assert!(matches!(
            out.messages[0].content[0],
            ContentBlock::Text { .. }
        ));
    }

    #[test]
    fn plain_string_message_still_maps_to_single_text_block() {
        let req = request(json!("hello"));
        let out = mapper().to_provider_request(&req);
        let v = serde_json::to_value(&out.messages[0].content).unwrap();
        assert_eq!(v, json!([{"type": "text", "text": "hello"}]));
    }
}
