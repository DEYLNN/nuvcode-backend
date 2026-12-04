use crate::error::GatewayError;
use crate::types::chat::{
    ChatCompletionChunk, ChatCompletionResponse, Choice, ChunkChoice, Delta, Message, ToolCall,
    Usage,
};

use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde_json::Value;

use super::auth::SubqCredential;
use super::constants;

pub struct SubqClient {
    http: Client,
}

impl SubqClient {
    pub fn new() -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(
                    constants::DEFAULT_TIMEOUT_SECS,
                ))
                .build()
                .expect("Failed to build HTTP client"),
        }
    }

    fn headers(
        &self,
        builder: reqwest::RequestBuilder,
        cred: &SubqCredential,
    ) -> reqwest::RequestBuilder {
        builder
            .header("Authorization", format!("Bearer {}", cred.api_key))
            .header("Content-Type", "application/json")
            .header("User-Agent", constants::USER_AGENT)
    }

    /// Non-streaming request via `/v1/responses` (OpenAI Responses API).
    /// Translates chat completions request → responses request, then
    /// responses response → chat completions response.
    pub async fn send_collect(
        &self,
        body: Value,
        cred: &SubqCredential,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let url = format!("{}/responses", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Subq HTTP: {}", e)))?;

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
            .map_err(|e| GatewayError::ProviderError(format!("Subq parse: {}", e)))?;

        // Extract assistant text from output[].content[].text where type == "message"
        let content = json
            .get("output")
            .and_then(|o| o.as_array())
            .and_then(|arr| {
                arr.iter().find_map(|item| {
                    if item.get("type").and_then(|t| t.as_str()) == Some("message") {
                        item.get("content")
                            .and_then(|c| c.as_array())
                            .and_then(|content_arr| {
                                content_arr.iter().find_map(|c_item| {
                                    if c_item.get("type").and_then(|t| t.as_str())
                                        == Some("output_text")
                                    {
                                        c_item.get("text").and_then(|t| t.as_str()).map(String::from)
                                    } else {
                                        None
                                    }
                                })
                            })
                    } else {
                        None
                    }
                })
            });

        // Extract tool calls from output[] where type == "function_call"
        let tool_calls: Option<Vec<ToolCall>> = json
            .get("output")
            .and_then(|o| o.as_array())
            .and_then(|arr| {
                let calls: Vec<ToolCall> = arr
                    .iter()
                    .filter_map(|item| {
                        if item.get("type").and_then(|t| t.as_str()) == Some("function_call") {
                            let id = item
                                .get("call_id")
                                .and_then(|v| v.as_str())
                                .or_else(|| item.get("id").and_then(|v| v.as_str()))
                                .unwrap_or("call")
                                .to_string();
                            let name = item
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let arguments = item
                                .get("arguments")
                                .and_then(|v| v.as_str())
                                .unwrap_or("{}")
                                .to_string();
                            Some(ToolCall {
                                id,
                                type_: "function".to_string(),
                                function: crate::types::chat::ToolCallFunction {
                                    name,
                                    arguments,
                                },
                            })
                        } else {
                            None
                        }
                    })
                    .collect();
                if calls.is_empty() { None } else { Some(calls) }
            });

        // Map usage: input_tokens → prompt_tokens, output_tokens → completion_tokens
        let usage = json.get("usage").map(|u| Usage {
            prompt_tokens: u
                .get("input_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as u32,
            completion_tokens: u
                .get("output_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as u32,
            total_tokens: u
                .get("total_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as u32,
        });

        let finish_reason = if tool_calls.is_some() {
            "tool_calls"
        } else {
            "stop"
        };

        Ok(ChatCompletionResponse {
            id: json
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("subq-unknown")
                .to_string(),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            model: json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("subq")
                .to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content,
                    tool_calls,
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                },
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage: usage.or(Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            })),
        })
    }

    /// Streaming request via `/v1/responses` (OpenAI Responses API).
    /// Parses SSE events and translates to chat completion chunks.
    pub async fn send_stream(
        &self,
        body: Value,
        cred: &SubqCredential,
    ) -> Result<BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>, GatewayError> {
        let url = format!("{}/responses", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Subq HTTP: {}", e)))?;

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

        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("subq")
            .to_string();
        let upstream = response.bytes_stream();

        let parsed = async_stream::try_stream! {
            let mut buffer = String::new();
            let mut collected_usage: Option<Usage> = None;
            let first_chunk_timeout = std::time::Duration::from_secs(constants::STREAM_FIRST_CHUNK_TIMEOUT_SECS);
            let stall_timeout = std::time::Duration::from_secs(constants::STREAM_STALL_TIMEOUT_SECS);
            let mut first = true;
            futures::pin_mut!(upstream);
            loop {
                let wait = if first { first_chunk_timeout } else { stall_timeout };
                first = false;
                let next = tokio::time::timeout(wait, upstream.next()).await
                    .map_err(|_| GatewayError::ProviderError(format!("Subq stream timeout: {}s", wait.as_secs())))?;
                let Some(maybe_bytes) = next else { break };
                let bytes = maybe_bytes.map_err(|e| GatewayError::ProviderError(format!("Subq stream read: {}", e)))?;
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                // Responses API SSE format: "event: <type>\ndata: {json}\n\n"
                while let Some(frame_end) = buffer.find("\n\n") {
                    let frame = buffer[..frame_end].to_string();
                    buffer = buffer[frame_end + 2..].to_string();
                    let mut event_type: Option<String> = None;
                    let mut data_str: Option<String> = None;
                    for line in frame.lines() {
                        let line = line.trim();
                        if let Some(ev) = line.strip_prefix("event:") {
                            event_type = Some(ev.trim().to_string());
                        } else if let Some(data) = line.strip_prefix("data:") {
                            data_str = Some(data.trim().to_string());
                        }
                    }
                    let Some(data_str) = data_str else { continue };
                    if data_str.is_empty() || data_str == "[DONE]" { continue; }
                    let Ok(v) = serde_json::from_str::<Value>(&data_str) else { continue };
                    let ev_type = event_type.as_deref().or_else(|| {
                        v.get("type").and_then(|t| t.as_str())
                    });

                    match ev_type {
                        Some("response.output_text.delta") => {
                            if let Some(delta_text) = v.get("delta").and_then(|d| d.as_str()) {
                                yield ChatCompletionChunk {
                                    id: format!("chatcmpl-subq-{}", chrono::Utc::now().timestamp()),
                                    object: "chat.completion.chunk".to_string(),
                                    created: chrono::Utc::now().timestamp() as u64,
                                    model: model.to_string(),
                                    choices: vec![ChunkChoice {
                                        index: 0,
                                        delta: Delta {
                                            role: None,
                                            content: Some(delta_text.to_string()),
                                            reasoning_content: None,
                                            tool_calls: None,
                                        },
                                        finish_reason: None,
                                    }],
                                    usage: None,
                                };
                            }
                        }
                        Some("response.function_call_arguments.delta") => {
                            // Stream tool call argument deltas
                            if let Some(delta_args) = v.get("delta").and_then(|d| d.as_str()) {
                                let call_id = v.get("call_id").and_then(|c| c.as_str())
                                    .or_else(|| v.get("item_id").and_then(|c| c.as_str()))
                                    .unwrap_or("call").to_string();
                                let name = v.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                                yield ChatCompletionChunk {
                                    id: format!("chatcmpl-subq-{}", chrono::Utc::now().timestamp()),
                                    object: "chat.completion.chunk".to_string(),
                                    created: chrono::Utc::now().timestamp() as u64,
                                    model: model.to_string(),
                                    choices: vec![ChunkChoice {
                                        index: 0,
                                        delta: Delta {
                                            role: None,
                                            content: None,
                                            reasoning_content: None,
                                            tool_calls: Some(vec![crate::types::chat::ChunkToolCall {
                                                index: 0,
                                                id: Some(call_id),
                                                type_: Some("function".to_string()),
                                                function: Some(crate::types::chat::ChunkToolCallFunction {
                                                    name: if name.is_empty() { None } else { Some(name) },
                                                    arguments: Some(delta_args.to_string()),
                                                }),
                                            }]),
                                        },
                                        finish_reason: None,
                                    }],
                                    usage: None,
                                };
                            }
                        }
                        Some("response.completed") => {
                            // Extract usage from the full response object
                            if let Some(resp) = v.get("response") {
                                if let Some(u) = resp.get("usage") {
                                    collected_usage = Some(Usage {
                                        prompt_tokens: u.get("input_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
                                        completion_tokens: u.get("output_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
                                        total_tokens: u.get("total_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
                                    });
                                }
                            }
                            let final_usage = collected_usage.take();
                            yield ChatCompletionChunk {
                                id: format!("chatcmpl-subq-{}", chrono::Utc::now().timestamp()),
                                object: "chat.completion.chunk".to_string(),
                                created: chrono::Utc::now().timestamp() as u64,
                                model: model.to_string(),
                                choices: vec![ChunkChoice {
                                    index: 0,
                                    delta: Delta {
                                        role: None,
                                        content: None,
                                        reasoning_content: None,
                                        tool_calls: None,
                                    },
                                    finish_reason: Some("stop".to_string()),
                                }],
                                usage: final_usage,
                            };
                        }
                        _ => {
                            // Ignore: response.created, response.in_progress,
                            // response.output_item.added/done, reasoning events, etc.
                        }
                    }
                }
            }
        };
        Ok(parsed.boxed())
    }
}
