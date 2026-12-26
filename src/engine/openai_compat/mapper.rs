use crate::engine::openai_compat::config::OpenAIConfig;
use crate::engine::openai_compat::types::{ChatRequest, ChatResponse, StreamChunk};
use crate::error::GatewayError;
use crate::providers::spec::MaxTokensField;
use crate::services::thinking_filter;
use crate::types::chat::{ChatCompletionRequest, ChatCompletionResponse, Choice, Message, Usage};
use crate::types::model::Model;
use std::sync::Arc;

/// Generic mapper for OpenAI-compatible providers.
/// Generic mapper for OpenAI-compatible providers.
#[derive(Clone)]
pub struct Mapper {
    config: Arc<OpenAIConfig>,
}

impl Mapper {
    pub fn new(config: Arc<OpenAIConfig>) -> Self {
        Self { config }
    }

    /// True when this model's reasoning_content must be suppressed downstream
    /// (model still thinks provider-side / internally).
    fn hide_reasoning(&self, model: &str) -> bool {
        self.config
            .models
            .iter()
            .any(|m| m.id == model && m.hide_reasoning)
    }

    pub fn to_provider_request(&self, gateway_req: &ChatCompletionRequest) -> ChatRequest {
        let model = gateway_req
            .model
            .strip_prefix(&format!("{}/", self.config.model_prefix))
            .unwrap_or(&gateway_req.model)
            .to_string();

        let quirks = &self.config.quirks;

        // Handle max_tokens field choice
        let (max_tokens, max_completion_tokens) = match quirks.max_tokens_field {
            MaxTokensField::MaxTokens => (gateway_req.max_tokens, None),
            MaxTokensField::MaxCompletionTokens => (None, gateway_req.max_tokens),
        };

        let reasoning_effort = gateway_req.reasoning_effort.clone().filter(|_| {
            self.config
                .models
                .iter()
                .any(|m| m.id == model && m.reasoning)
        });

        ChatRequest {
            model,
            messages: gateway_req.messages.clone(),
            temperature: quirks
                .force_temperature
                .or(gateway_req.temperature)
                .or(quirks.default_temperature),
            max_tokens,
            max_completion_tokens,
            top_p: gateway_req.top_p,
            stream: gateway_req.stream.unwrap_or(false),
            stream_options: if quirks.drop_stream_options {
                None
            } else {
                // When streaming, ensure `stream_options.include_usage = true` so upstream
                // emits a final chunk with usage fields — required for our /usage tracker
                // to record prompt/completion tokens. If the caller already set it, respect
                // their value (don't override false→true unless the gateway forces it).
                let is_streaming = gateway_req.stream.unwrap_or(false);
                let mut opts = gateway_req.stream_options.clone();
                if is_streaming {
                    let val = opts.get_or_insert(serde_json::json!({}));
                    if let Some(obj) = val.as_object_mut() {
                        obj.entry("include_usage".to_string())
                            .or_insert(serde_json::Value::Bool(true));
                    }
                }
                opts
            },
            tools: if quirks.drop_tools {
                None
            } else {
                gateway_req.tools.clone()
            },
            tool_choice: if quirks.drop_tool_choice {
                None
            } else {
                gateway_req.tool_choice.clone()
            },
            reasoning_effort,
        }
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

    pub fn to_gateway_response(&self, provider_resp: &ChatResponse) -> ChatCompletionResponse {
        let choices: Vec<Choice> = provider_resp
            .choices
            .iter()
            .map(|c| {
                let raw_content = c.message.content.clone().unwrap_or_default();
                let content = self.filter_thinking_for(&provider_resp.model, &raw_content);
                Choice {
                    index: c.index,
                    message: Message {
                        role: c.message.role.clone(),
                        content: if content.is_empty() {
                            None
                        } else {
                            Some(content.into())
                        },
                        tool_calls: c.message.tool_calls.clone(),
                        tool_call_id: None,
                        name: None,
                        reasoning_content: if self.hide_reasoning(&provider_resp.model) {
                            None
                        } else {
                            c.message.reasoning_content.clone()
                        },
                    },
                    finish_reason: c.finish_reason.clone(),
                }
            })
            .collect();

        let usage = provider_resp.usage.clone().map(|u| Usage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });

        ChatCompletionResponse {
            id: provider_resp.id.clone(),
            object: provider_resp.object.clone(),
            created: provider_resp.created,
            model: format!("{}/{}", self.config.model_prefix, provider_resp.model),
            choices,
            usage,
        }
    }

    pub fn parse_stream_chunk(&self, line: &str) -> Result<StreamChunk, GatewayError> {
        if line.is_empty() {
            return Err(GatewayError::ProviderError("Empty SSE line".into()));
        }
        let data = line.strip_prefix("data: ").ok_or_else(|| {
            GatewayError::ProviderError("SSE line missing 'data: ' prefix".into())
        })?;

        if data == "[DONE]" {
            return Err(GatewayError::ProviderError("Stream done".into()));
        }

        serde_json::from_str::<StreamChunk>(data).map_err(|e| {
            GatewayError::ProviderError(format!(
                "Failed to parse SSE chunk: {} - data: {}",
                e, data
            ))
        })
    }

    pub fn to_gateway_chunk(&self, chunk: &StreamChunk) -> crate::types::chat::ChatCompletionChunk {
        let delta = chunk
            .choices
            .first()
            .map(|c| c.delta.clone())
            .unwrap_or_else(|| crate::engine::openai_compat::types::StreamDelta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning_content: None,
            });

        crate::types::chat::ChatCompletionChunk {
            id: chunk.id.clone().unwrap_or_default(),
            object: "chat.completion.chunk".into(),
            created: chunk.created.unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
            }),
            model: chunk.model.clone().unwrap_or_default(),
            choices: vec![crate::types::chat::ChunkChoice {
                index: chunk.choices.first().map(|c| c.index).unwrap_or(0),
                delta: crate::types::chat::Delta {
                    role: delta.role,
                    content: delta.content.map(|c| {
                        self.filter_thinking_for(chunk.model.as_deref().unwrap_or(""), &c)
                    }),
                    reasoning_content: if self.hide_reasoning(chunk.model.as_deref().unwrap_or(""))
                    {
                        None
                    } else {
                        delta.reasoning_content
                    },
                    tool_calls: delta.tool_calls,
                },
                finish_reason: chunk.choices.first().and_then(|c| c.finish_reason.clone()),
            }],
            usage: chunk.usage.clone().map(|u| Usage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
            }),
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

    pub fn token_economy(&self, _model_id: &str) -> (u32, u32) {
        (65536, 4096)
    }
}
