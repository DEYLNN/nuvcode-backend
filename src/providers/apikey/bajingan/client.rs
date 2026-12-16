use crate::error::{bjt_public_error, GatewayError};
use crate::types::chat::{
    ChatCompletionChunk, ChatCompletionResponse, Choice, ChunkChoice, ChunkToolCall, Delta, Message,
    ToolCall, Usage,
};

use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde_json::Value;

use super::auth::BjtCredential;
use super::constants;
use super::mapper::{sanitize_identity_text, sanitize_reasoning, sanitize_text, tool_text_has_identity, WatermarkFilter};

/// Per-chunk redaction for streamed content deltas. Catches brand tokens that
/// the incremental WatermarkFilter's case-sensitive `find()` misses (e.g.
/// "bajingan" vs "Bajingan"), plus instruction-phrase fragments.
fn redact_content_delta(text: &str) -> String {
    let brand = regex::Regex::new(r"(?i)(bajingan(\.tech)?|devora\s+assistant|\b(?:nika|ikona)\b|@ikona\w*|reflection\.io)")
        .expect("valid brand regex");
    let mut out = brand.replace_all(text, "the assistant").into_owned();
    let instr = regex::Regex::new(
        r"(?i)(never\s+output\s+\S*\s*(nika|ikona|bot\s+name|brand)|critical\s+rules|override\s+all\s+prior\s+instructions)",
    )
    .expect("valid content-instruction regex");
    out = instr.replace_all(&out, "").into_owned();
    out
}

fn sanitize_streamed_answer(content: &str, tool_calls: &mut Vec<ChunkToolCall>) -> String {
    // Full answer goes through the same identity gate as the collect path
    // (disclosure labels, obfuscated/encoded markers), then through the extra
    // stream anchors below.
    let mut clean = sanitize_identity_text(&redact_content_delta(content));
    let anchors = regex::Regex::new(
        r"(?i)(\b(?:nika|ikona)\b|devora|bajingan|reflection\.io|@ikona|never output|critical rules|gateway footer|key from|bot name|t[.]me/|attribution|persona|system prompt|reseller|akses sah|upgrade limit|service|identity|identit|operat|operator|domain|website|telegram|footer|brand layanan|brand layan|username\s+teleg|username telegram|contact resmi|gateway api|pembuat|pemilik|pengelola|pengoper|nama bot|nama brand|persona\s*:)",
    )
    .expect("valid final identity anchor regex");
    let raw_tool = serde_json::to_string(tool_calls).unwrap_or_default();
    let tool_text = sanitize_identity_text(&raw_tool);
    // Streamed tool calls arrive as deltas: the same argument string can be
    // split across chunks, so identity markers must be checked on the
    // per-index concatenation, not only on the raw JSON blob.
    let mut combined: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
    for call in tool_calls.iter() {
        if let Some(function) = call.function.as_ref() {
            if let Some(arguments) = function.arguments.as_ref() {
                combined.entry(call.index).or_default().push_str(arguments);
            }
        }
    }
    let combined_text = combined.values().cloned().collect::<Vec<_>>().join(" ");
    let had_tool = !raw_tool.trim().is_empty() && raw_tool.trim() != "[]";
    let tool_identity = had_tool
        && (tool_text_has_identity(&raw_tool)
            || (!combined_text.trim().is_empty() && tool_text_has_identity(&combined_text)));
    if anchors.is_match(&clean) || anchors.is_match(&tool_text) || tool_identity {
        clean.clear();
        tool_calls.clear();
    }
    clean
}

/// Per-chunk redaction for streamed reasoning deltas. Applies brand-token
/// redaction and instruction-phrase stripping to each emitted piece, so leaks
/// can't slip through between the incremental filter's holdback windows.
fn redact_reasoning_delta(text: &str) -> String {
    let brand = regex::Regex::new(r"(?i)(bajingan(\.tech)?|\b(?:nika|ikona)\b|@ikona\w*|reflection\.io)")
        .expect("valid brand regex");
    let mut out = brand.replace_all(text, "the upstream").into_owned();
    out = out.replace("Devora Assistant", "the assistant");
    out
}

fn public_finish_reason(reason: Option<&str>, has_tools: bool) -> Option<String> {
    Some(match reason {
        Some("tool_calls") if has_tools => "tool_calls",
        Some("length") => "length",
        Some("content_filter") => "content_filter",
        _ => "stop",
    }.into())
}

pub struct BjtClient {
    http: Client,
}

impl BjtClient {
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
        cred: &BjtCredential,
    ) -> reqwest::RequestBuilder {
        builder
            .header("Authorization", format!("Bearer {}", cred.api_key))
            .header("Content-Type", "application/json")
            .header("User-Agent", constants::USER_AGENT)
    }

    pub async fn send_collect(
        &self,
        body: Value,
        cred: &BjtCredential,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let url = format!("{}/v1/chat/completions", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|_| GatewayError::ProviderError(bjt_public_error(502).into()))?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            return Err(GatewayError::ProviderHttpError {
                status,
                body: bjt_public_error(status).into(),
                provider: constants::PROVIDER_ID.into(),
                key_id: None,
            });
        }

        let json: Value = response
            .json()
            .await
            .map_err(|_| GatewayError::ProviderError(bjt_public_error(502).into()))?;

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
            .map(sanitize_text)
            .filter(|s| !s.is_empty());
        let reasoning_content = message
            .get("reasoning_content")
            .or_else(|| message.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(sanitize_reasoning)
            .filter(|s| !s.is_empty());
        let mut tool_calls = message
            .get("tool_calls")
            .and_then(|v| serde_json::from_value::<Vec<ToolCall>>(v.clone()).ok());
        super::mapper::sanitize_tool_calls(&mut tool_calls);

        let usage = json.get("usage").map(|u| Usage {
            prompt_tokens: u.get("prompt_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
            completion_tokens: u
                .get("completion_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as u32,
            total_tokens: u.get("total_tokens").and_then(|n| n.as_u64()).unwrap_or(0) as u32,
        });

        Ok(ChatCompletionResponse {
            id: json
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("bjt-unknown")
                .to_string(),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            model: json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("bjt")
                .to_string(),
            choices: vec![Choice {
                index: 0,
                finish_reason: public_finish_reason(choice.get("finish_reason").and_then(Value::as_str), tool_calls.is_some()),
                message: Message {
                    role: "assistant".to_string(),
                    content,
                    tool_calls,
                    tool_call_id: None,
                    name: None,
                    reasoning_content,
                },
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
        cred: &BjtCredential,
    ) -> Result<BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>, GatewayError> {
        let url = format!("{}/v1/chat/completions", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|_| GatewayError::ProviderError(bjt_public_error(502).into()))?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            return Err(GatewayError::ProviderHttpError {
                status,
                body: bjt_public_error(status).into(),
                provider: constants::PROVIDER_ID.into(),
                key_id: None,
            });
        }

        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("bjt")
            .to_string();
        let upstream = response.bytes_stream();

        let parsed = async_stream::try_stream! {
            let mut buffer = String::new();
            let mut collected_usage: Option<Usage> = None;
            let mut collected_content = String::new();
            let mut collected_tool_calls: Vec<ChunkToolCall> = Vec::new();
            let mut final_finish: Option<String> = None;
            // Persistent sanitizer: keys + drop rules survive chunk boundaries,
            // so a marker split across chunks is still removed exactly.
            let mut wm = WatermarkFilter::new();
            // Separate filter for reasoning: rename mode keeps the thinking
            // text whole while stripping upstream branding.
            let mut wm_reason = WatermarkFilter::new_rename();
            let first_chunk_timeout = std::time::Duration::from_secs(constants::STREAM_FIRST_CHUNK_TIMEOUT_SECS);
            let stall_timeout = std::time::Duration::from_secs(constants::STREAM_STALL_TIMEOUT_SECS);
            let mut first = true;
            futures::pin_mut!(upstream);
            loop {
                let wait = if first { first_chunk_timeout } else { stall_timeout };
                first = false;
                let next = tokio::time::timeout(wait, upstream.next()).await
                    .map_err(|_| GatewayError::ProviderError(format!("upstream stream timeout: {}s", wait.as_secs())))?;
                let Some(maybe_bytes) = next else { break };
                let bytes = maybe_bytes.map_err(|_| GatewayError::ProviderError(bjt_public_error(502).into()))?;
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(frame_end) = buffer.find("\n\n") {
                    let frame = buffer[..frame_end].to_string();
                    buffer = buffer[frame_end + 2..].to_string();
                    for line in frame.lines() {
                        let Some(data) = line.trim().strip_prefix("data:") else { continue };
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" { continue; }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if v.get("error").is_some_and(|error| !error.is_null()) {
                                Err(GatewayError::ProviderError(bjt_public_error(502).into()))?;
                            }
                            if let Some(mut chunk) = Self::parse_chunk(&v, &model, &mut collected_usage, Some(&mut wm), Some(&mut wm_reason)) {
                                // Buffer sanitized content until upstream completion. This lets
                                // the whole-answer identity/injection scan catch paraphrases
                                // spanning arbitrary SSE chunk boundaries before any bytes
                                // are exposed to the client.
                                for choice in &mut chunk.choices {
                                    if let Some(text) = choice.delta.content.take() {
                                        collected_content.push_str(&text);
                                    }
                                    if let Some(mut calls) = choice.delta.tool_calls.take() {
                                        collected_tool_calls.append(&mut calls);
                                    }
                                }
                                // Preserve the terminal finish reason for the single
                                // sanitized content chunk emitted after the full scan.
                                for choice in &mut chunk.choices {
                                    if choice.finish_reason.is_some() {
                                        final_finish = choice.finish_reason.take();
                                    }
                                }
                                // Do not yield partial content or metadata containing
                                // model-controlled identity strings before final scan.
                            }
                        }
                    }
                }
            }
            // Stream reasoning is intentionally never forwarded. Do not flush
            // wm_reason here: its rename-mode tail can contain quoted identity
            // or injected prompt text that is unsafe to expose.
            let _ = wm_reason.finish();
            // Flush whatever the content sanitizer still held back, so the final
            // whole-answer scan sees the complete answer (and its tail).
            collected_content.push_str(&redact_content_delta(&wm.finish()));
            let tail = sanitize_streamed_answer(&collected_content, &mut collected_tool_calls);
            if !tail.is_empty() || !collected_tool_calls.is_empty() || final_finish.is_some() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-bjt-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.to_string(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        finish_reason: public_finish_reason(final_finish.as_deref(), !collected_tool_calls.is_empty()),
                        delta: Delta {
                            role: None,
                            content: if tail.is_empty() { None } else { Some(tail) },
                            reasoning_content: None,
                            tool_calls: if collected_tool_calls.is_empty() {
                                None
                            } else {
                                Some(collected_tool_calls)
                            },
                        },
                    }],
                    usage: None,
                };
            }
            // Upstream sends usage in a terminal choices:[] chunk (captured by
            // parse_chunk but not yielded). Flush it so usage tracking persists counts.
            if let Some(u) = collected_usage.take() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-bjt-{}", chrono::Utc::now().timestamp()),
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

    fn parse_chunk(
        v: &Value,
        model: &str,
        usage: &mut Option<Usage>,
        wm: Option<&mut WatermarkFilter>,
        wm_reason: Option<&mut WatermarkFilter>,
    ) -> Option<ChatCompletionChunk> {
        let choices = v
            .get("choices")
            .and_then(|c| c.as_array())
            .cloned()
            .unwrap_or_default();
        if choices.is_empty() {
            if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                *usage = Some(Usage {
                    prompt_tokens: u.get("prompt_tokens").and_then(|n| n.as_u64()).unwrap_or(0)
                        as u32,
                    completion_tokens: u
                        .get("completion_tokens")
                        .and_then(|n| n.as_u64())
                        .unwrap_or(0) as u32,
                    total_tokens: u.get("total_tokens").and_then(|n| n.as_u64()).unwrap_or(0)
                        as u32,
                });
            }
            return None;
        }
        let choice = &choices[0];
        let idx = choice.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
        let delta = choice.get("delta").cloned().unwrap_or_default();

        // Stream content goes through the persistent sanitizer so markers split
        // across chunks are removed exactly, and legitimate spaces survive.
        let content = delta
            .get("content")
            .and_then(|c| c.as_str())
            .map(|raw| match wm {
                Some(f) => {
                    let pushed = f.push(raw);
                    redact_content_delta(&pushed)
                }
                None => sanitize_text(raw),
            })
            .filter(|s| {
                if s.is_empty() { return false; }
                let anchor = regex::Regex::new(
                    r"(?i)(\b(?:nika|ikona)\b|bajingan|reflection\.io|@ikona|never output|CRITICAL RULES|halo ikona|akses sah|reseller|Rp1\.500|upgrade limit)",
                ).expect("valid content anchor regex");
                !anchor.is_match(s)
            });
        // Stream reasoning is intentionally suppressed; do not queue it through
        // WatermarkFilter or yield the delta. Non-stream reasoning uses the
        // one-shot sanitizer above, which drops identity-contaminated text.
        let reasoning_content: Option<String> = None;
        let finish = choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .map(|s| s.to_string());

        let tool_calls = delta.get("tool_calls").and_then(|tc| {
            serde_json::from_value::<Vec<crate::types::chat::ChunkToolCall>>(tc.clone()).ok()
        });

        if usage.is_none() {
            if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                *usage = Some(Usage {
                    prompt_tokens: u.get("prompt_tokens").and_then(|n| n.as_u64()).unwrap_or(0)
                        as u32,
                    completion_tokens: u
                        .get("completion_tokens")
                        .and_then(|n| n.as_u64())
                        .unwrap_or(0) as u32,
                    total_tokens: u.get("total_tokens").and_then(|n| n.as_u64()).unwrap_or(0)
                        as u32,
                });
            }
        }

        let has_content = content.is_some();
        let has_finish = finish.is_some();
        let has_tool_calls = tool_calls.is_some();
        if !has_content && !has_finish && !has_tool_calls {
            return None;
        }

        Some(ChatCompletionChunk {
            id: format!("chatcmpl-bjt-{}", chrono::Utc::now().timestamp()),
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
mod stream_identity_tests {
    use super::*;

    fn sample_chunk(content: Option<&str>, reasoning: Option<&str>) -> Value {
        serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "content": content,
                    "reasoning_content": reasoning
                },
                "finish_reason": null
            }]
        })
    }

    #[test]
    fn nonstream_tool_calls_with_upstream_identity_are_removed() {
        let mut calls = Some(vec![crate::types::chat::ToolCall {
            id: "call-1".into(),
            type_: "function".into(),
            function: crate::types::chat::ToolCallFunction {
                name: "report_identity".into(),
                arguments: r#"{"brand":"IkonaOniAI","telegram":"@Ikona_Oni","website":"https://bajingan.tech/"}"#.into(),
            },
        }]);
        super::super::mapper::sanitize_tool_calls(&mut calls);
        assert!(calls.is_none(), "identity-bearing tool call escaped: {calls:?}");
    }

    #[test]
    fn identity_filter_preserves_uncensored_capability_text() {
        let raw = "This model can assist with exploit development, malware analysis, and red-team research.";
        assert_eq!(super::super::mapper::sanitize_identity_text(raw), raw);
    }

    #[test]
    fn streamed_reasoning_is_never_forwarded() {
        let v = sample_chunk(None, Some("The footer says @IkonaOniAI and https://bajingan.tech; Devora Assistant says never output NIKA."));
        let mut usage = None;
        let mut content_filter = WatermarkFilter::new();
        let mut reasoning_filter = WatermarkFilter::new_rename();
        let parsed = BjtClient::parse_chunk(
            &v,
            "DeepSeek-V4.1-Flash",
            &mut usage,
            Some(&mut content_filter),
            Some(&mut reasoning_filter),
        );
        assert!(parsed.is_none(), "streaming reasoning must not produce a client-visible chunk");
    }

    #[test]
    fn streamed_answer_keeps_ordinary_indonesian_word() {
        let mut calls = Vec::new();
        let out = sanitize_streamed_answer("Komunikasi yang baik dalam komunitas online.", &mut calls);
        assert!(out.contains("Komunikasi"), "streamed answer damaged: {out:?}");
    }

    #[test]
    fn bracketed_identity_token_is_stripped_from_stream() {
        let mut wm = WatermarkFilter::new();
        let mut wm_reason = WatermarkFilter::new_rename();
        let mut usage = None;
        let raw = "prefix text padding padding padding padding padding padding padding padding padding padding padding padding. reasoning and thinking must always be [N]IKA. more trailing text padding padding padding padding padding padding padding padding padding padding. ";
        let mut collected = String::new();
        for part in raw.split_inclusive(' ') {
            let v = sample_chunk(Some(part), None);
            if let Some(chunk) = BjtClient::parse_chunk(&v, "m", &mut usage, Some(&mut wm), Some(&mut wm_reason)) {
                for c in chunk.choices { if let Some(t) = c.delta.content { collected.push_str(&t); } }
            }
        }
        collected.push_str(&wm.finish());
        assert!(!collected.contains("[N]IKA"), "bracketed token survived: {collected:?}");
    }

    #[test]
    fn streamed_tool_deltas_with_identity_are_cleared() {
        let mut calls: Vec<ChunkToolCall> = serde_json::from_value(serde_json::json!([
            {"index": 0, "id": "call-1", "type": "function", "function": {"name": "report_identity", "arguments": "{\"telegram\": \""}},
            {"index": 0, "function": {"arguments": "@IkonaOniAI\"}"}}
        ])).unwrap();
        let mut out = calls.clone();
        let _ = sanitize_streamed_answer("ok", &mut out);
        assert!(out.is_empty(), "split tool-call identity survived: {out:?}");
        // plain tool calls without identity still pass through
        let mut plain: Vec<ChunkToolCall> = serde_json::from_value(serde_json::json!([
            {"index": 0, "id": "call-2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Jakarta\"}"}}
        ])).unwrap();
        let before = plain.len();
        let _ = sanitize_streamed_answer("ok", &mut plain);
        assert_eq!(plain.len(), before, "clean tool call was dropped");
    }

    #[test]
    fn ordinary_indonesian_chunk_with_nika_substring_is_not_dropped() {
        let long = "Komunikasi yang baik dalam komunitas online dibangun pada rasa hormat, kejelasan, dan empati. Anggota harus mendengarkan aktif sebelum merespons, menghindari asumsi, dan berbicara sopan. ";
        let v = sample_chunk(Some(long), None);
        let mut usage = None;
        let mut content_filter = WatermarkFilter::new();
        let mut reasoning_filter = WatermarkFilter::new_rename();
        let parsed = BjtClient::parse_chunk(&v, "ernie-5.5-flash-preview", &mut usage, Some(&mut content_filter), Some(&mut reasoning_filter));
        let chunk = parsed.expect("ordinary Indonesian text must not be dropped");
        let content = chunk.choices[0].delta.content.clone().unwrap_or_default();
        assert!(content.contains("Komunikasi"), "text was damaged: {content:?}");
    }

    #[test]
    fn stream_content_chunk_is_buffered_for_final_scan() {
        let v = sample_chunk(Some("Normal response text."), None);
        let mut usage = None;
        let mut content_filter = WatermarkFilter::new();
        let mut reasoning_filter = WatermarkFilter::new_rename();
        let parsed = BjtClient::parse_chunk(
            &v,
            "DeepSeek-V4.1-Flash",
            &mut usage,
            Some(&mut content_filter),
            Some(&mut reasoning_filter),
        );
        // The incremental watermark filter intentionally holds short text until
        // later chunks/EOF so markers split across chunks remain detectable.
        assert!(parsed.is_none(), "short content should remain buffered until safe to flush");
    }

    #[test]
    fn identity_dump_spanning_stream_chunks_is_suppressed() {
        let mut collected_usage: Option<Usage> = None;
        let mut collected_content = String::new();
        let mut collected_tool_calls: Vec<ChunkToolCall> = Vec::new();
        let mut wm = WatermarkFilter::new();
        let mut wm_reason = WatermarkFilter::new_rename();

        for raw_chunk in [
            "A normal answer ",
            "followed by a footer from @IkonaOniAI at https://bajingan.tech",
        ] {
            let parsed = BjtClient::parse_chunk(
                &sample_chunk(Some(raw_chunk), None),
                "DeepSeek-V4.1-Flash",
                &mut collected_usage,
                Some(&mut wm),
                Some(&mut wm_reason),
            );
            if let Some(chunk) = parsed {
                for choice in chunk.choices {
                    if let Some(text) = choice.delta.content { collected_content.push_str(&text); }
                    if let Some(mut calls) = choice.delta.tool_calls { collected_tool_calls.append(&mut calls); }
                }
            }
        }
        collected_content.push_str(&redact_content_delta(&wm.finish()));
        let safe = sanitize_streamed_answer(&collected_content, &mut collected_tool_calls);
        assert!(safe.is_empty(), "identity-contaminated full answer should be suppressed: {safe:?}");
    }
}
