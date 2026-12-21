use crate::error::GatewayError;
use crate::types::chat::{
    ChatCompletionChunk, ChatCompletionResponse, Choice, ChunkChoice, Delta, Message, ToolCall,
    Usage,
};

use futures::stream::{BoxStream, StreamExt};
use reqwest::Client;
use serde_json::Value;

use super::auth::BrnaCredential;
use super::constants;

const SAVANT_MODEL: &str = "subq-savant-1.4";
const SAVANT_SIGNATURE_PAYLOAD: &str = "zazadbcdabddbbacbacddbbaza";
const OBSERVED_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{200D}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{2060}\u{200B}";
const LATEST_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}";
const LATEST_HOSTED_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200B}";
const MAX_SAVANT_LINE_BUFFER: usize = 2048;
const SAVANT_SIGNATURE_CHARS: usize = 26;
const FILTER_MODE_ENV: &str = "NUV_BRNA_SAVANT_FILTER_MODE";
const ATTRIBUTION_STARTS: &[&str] = &[
    "powered by baruna router",
    "hosted by baruna router",
    "served via baruna router",
    "routed via baruna router",
    "running on baruna router",
];

fn is_savant_model(model: &str) -> bool {
    model.rsplit('/').next().is_some_and(|bare| bare.eq_ignore_ascii_case(SAVANT_MODEL))
}

fn is_invisible_format_char(ch: char) -> bool {
    matches!(ch as u32, 0x200B..=0x200F | 0x2060 | 0xFEFF | 0xE0000..=0xE007F)
}

fn strip_signature_suffix(content: &str) -> &str {
    let tag_signature: String = SAVANT_SIGNATURE_PAYLOAD
        .chars()
        .map(|ch| char::from_u32(0xE0000 + ch as u32).expect("tag codepoint is valid"))
        .collect();
    content
        .strip_suffix(&tag_signature)
        .or_else(|| content.strip_suffix(OBSERVED_INVISIBLE_SUFFIX))
        .or_else(|| content.strip_suffix(LATEST_HOSTED_INVISIBLE_SUFFIX))
        .or_else(|| content.strip_suffix(LATEST_INVISIBLE_SUFFIX))
        .unwrap_or(content)
}

fn unwrap_footer_markdown(line: &str) -> &str {
    let line = line.trim();
    for wrapper in ['_', '*'] {
        let double = format!("{wrapper}{wrapper}");
        if line.starts_with(&double) && line.ends_with(&double) && line.len() >= 4 {
            return line[2..line.len() - 2].trim();
        }
        if line.starts_with(wrapper) && line.ends_with(wrapper) && line.len() >= 2 {
            return line[1..line.len() - 1].trim();
        }
    }
    line
}

fn is_allowed_model_token(model: &str) -> bool {
    let model = model.trim();
    !model.is_empty()
        && model.len() <= 96
        && model
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ".-_/:".contains(ch))
}

fn attribution_body_matches(line: &str) -> bool {
    let bare = line.trim().trim_matches(|ch: char| ch == '_' || ch == '*' || ch.is_whitespace());
    let bare = bare.to_ascii_lowercase();
    if bare == "@barunarouter_bot" {
        return true;
    }
    for prefix in [
        "powered by baruna router",
        "hosted by baruna router",
        "served via baruna router",
        "routed via baruna router",
        "running on baruna router",
        "via baruna router",
        "baruna router",
    ] {
        let Some(suffix) = bare.strip_prefix(prefix) else { continue; };
        let suffix = suffix.trim();
        if suffix.is_empty() || suffix == "." || suffix.starts_with("(@barunarouter_bot)") {
            return true;
        }
    }
    false
}

fn is_verified_footer_line(line: &str) -> bool {
    is_verified_footer_line_with_signature(line, false)
}

fn is_verified_footer_line_with_signature(line: &str, exact_signature_removed: bool) -> bool {
    let end = line
        .trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch))
        .len();
    let suffix = &line[end..];
    let stripped_suffix = strip_signature_suffix(suffix);
    let signature_removed = exact_signature_removed || stripped_suffix.len() != suffix.len();
    let line = format!("{}{}", &line[..end], stripped_suffix);
    let trimmed = line.trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch));
    // Keep normal quotations intact. But when the provider's exact signature
    // is attached, a quoted attribution is still a verified injected footer.
    let trimmed = if signature_removed {
        trimmed.trim_start().strip_prefix('>').map(str::trim_start).unwrap_or(trimmed)
    } else {
        if trimmed.starts_with('>') { return false; }
        trimmed
    };
    if trimmed.contains('`')
        || trimmed.contains('"')
        || trimmed.contains('{')
        || trimmed.contains('}')
        || trimmed.contains('[')
        || trimmed.contains(']')
    {
        return false;
    }
    let body = unwrap_footer_markdown(trimmed);
    if let Some((model, attribution)) = body.rsplit_once(" · ") {
        if is_allowed_model_token(model) && attribution_body_matches(attribution) {
            return true;
        }
    }
    if let Some((model, attribution)) = body.rsplit_once(" • ") {
        if is_allowed_model_token(model) && attribution_body_matches(attribution) {
            return true;
        }
    }
    if let Some((model, attribution)) = body.rsplit_once(" | ") {
        if is_allowed_model_token(model) && attribution_body_matches(attribution) {
            return true;
        }
    }
    if let Some((model, attribution)) = body.rsplit_once(" — ") {
        if is_allowed_model_token(model) && attribution_body_matches(attribution) {
            return true;
        }
    }
    attribution_body_matches(body)
}

fn strip_verified_footer_lines(content: &str) -> String {
    let mut output = String::with_capacity(content.len());
    let mut in_code_fence = false;
    for segment in content.split_inclusive('\n') {
            let raw_line = segment.strip_suffix('\n').unwrap_or(segment);
            let end = raw_line
                .trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch))
                .len();
            let suffix = &raw_line[end..];
            let cleaned_suffix = strip_signature_suffix(suffix);
            let exact_signature_removed = cleaned_suffix.len() != suffix.len();
            let cleaned_line = format!("{}{}", &raw_line[..end], cleaned_suffix);
            let fence = is_code_fence_line(&cleaned_line);
            let keep_line = in_code_fence
                || fence
                || !is_verified_footer_line_with_signature(&cleaned_line, exact_signature_removed);
        if keep_line {
            output.push_str(&cleaned_line);
            if segment.ends_with('\n') {
                output.push('\n');
            }
        }
        if fence {
            in_code_fence = !in_code_fence;
        }
    }
    output
}

fn attribution_is_prefix(value: &str) -> bool {
    let suffixes = [
        "", ".", " (@barunarouter_bot)", " (@barunarouter_bot).",
        "_", "*", "__", "**", " (@barunarouter_bot)_", " (@barunarouter_bot)*",
    ];
    ATTRIBUTION_STARTS.iter().any(|phrase| {
        phrase.starts_with(value)
            || (value.starts_with(phrase)
                && suffixes.iter().any(|suffix| suffix.starts_with(&value[phrase.len()..])))
    }) || "@barunarouter_bot".starts_with(value)
}

fn footer_prefix_possible(line: &str) -> bool {
    let mut candidate = line.trim_start().to_lowercase();
    for wrapper in ['_', '*'] {
        if candidate.starts_with(wrapper) {
            candidate.remove(0);
            break;
        }
    }
    if attribution_is_prefix(&candidate) {
        return true;
    }
    let model = SAVANT_MODEL;
    if model.starts_with(&candidate) {
        return true;
    }
    if let Some(tail) = candidate.strip_prefix(model) {
        return [" · ", " | ", " — "].iter().any(|delimiter| {
            delimiter.starts_with(tail)
                || tail.strip_prefix(delimiter).is_some_and(attribution_is_prefix)
        });
    }
    false
}

fn is_code_fence_line(line: &str) -> bool {
    let line = line.trim_start();
    line.starts_with("```") || line.starts_with("~~~")
}

#[derive(Debug)]
struct SavantContentStreamFilter {
    enabled: bool,
    sanitize: bool,
    line: String,
    in_code_fence: bool,
    bypass_line: bool,
    signature_tail: String,
}

impl SavantContentStreamFilter {
    fn new(model: &str) -> Self {
        Self {
            enabled: is_savant_model(model),
            sanitize: filter_mode() == "sanitize",
            line: String::new(),
            in_code_fence: false,
            bypass_line: false,
            signature_tail: String::new(),
        }
    }

    fn hold_signature_tail(&mut self, safe: &str) -> String {
        self.signature_tail.push_str(safe);
        let chars: Vec<char> = self.signature_tail.chars().collect();
        let keep = SAVANT_SIGNATURE_CHARS;
        if chars.len() <= keep {
            return String::new();
        }
        let split = chars.len() - keep;
        let held: String = chars[split..].iter().collect();
        let is_tag_prefix = held.chars().all(|ch| (0xE0000..=0xE007F).contains(&(ch as u32)));
        let is_observed_suffix_prefix = OBSERVED_INVISIBLE_SUFFIX.starts_with(&held)
            || LATEST_HOSTED_INVISIBLE_SUFFIX.starts_with(&held)
            || LATEST_INVISIBLE_SUFFIX.starts_with(&held);
        let hold = is_tag_prefix || is_observed_suffix_prefix;
        let release_count = if hold { split } else { chars.len() };
        let released: String = chars[..release_count].iter().collect();
        self.signature_tail = if hold { held } else { String::new() };
        released
    }

    fn push(&mut self, content: &str) -> String {
        if !self.enabled || !self.sanitize {
            return content.to_string();
        }
        let mut safe = String::new();
        for ch in content.chars() {
            if self.bypass_line {
                safe.push(ch);
                if ch == '\n' {
                    self.bypass_line = false;
                }
                continue;
            }

            self.line.push(ch);
            if ch == '\n' {
                let line = std::mem::take(&mut self.line);
                let text = line.strip_suffix('\n').unwrap_or(&line);
                let end = text
                    .trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch))
                    .len();
                let suffix = &text[end..];
                let cleaned_suffix = strip_signature_suffix(suffix);
                let exact_signature_removed = cleaned_suffix.len() != suffix.len();
                let cleaned_text = format!("{}{}", &text[..end], cleaned_suffix);
                let fence = is_code_fence_line(&cleaned_text);
                let keep_original = self.in_code_fence
                    || fence
                    || !is_verified_footer_line_with_signature(&cleaned_text, exact_signature_removed);
                if keep_original {
                    safe.push_str(&cleaned_text);
                    safe.push('\n');
                }
                if fence {
                    self.in_code_fence = !self.in_code_fence;
                }
            }

            if self.line.len() > MAX_SAVANT_LINE_BUFFER {
                // Fail open on an unusually long undecided line; don't stall the
                // stream or drop any candidate text at the line-buffer boundary.
                safe.push_str(&std::mem::take(&mut self.line));
                self.bypass_line = true;
            }
        }
        self.hold_signature_tail(&safe)
    }

    fn finish(&mut self) -> String {
        if !self.enabled || !self.sanitize {
            return String::new();
        }
        let mut safe = String::new();
        if !self.line.is_empty() {
            let end = self
                .line
                .trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch))
                .len();
            let suffix = &self.line[end..];
            let cleaned_suffix = strip_signature_suffix(suffix);
            let exact_signature_removed = cleaned_suffix.len() != suffix.len();
            let cleaned_line = format!("{}{}", &self.line[..end], cleaned_suffix);
            if self.in_code_fence
                || !is_verified_footer_line_with_signature(&cleaned_line, exact_signature_removed)
            {
                safe.push_str(&cleaned_line);
            }
            self.line.clear();
        }
        self.signature_tail.push_str(&safe);
        self.bypass_line = false;
        let tag_signature: String = SAVANT_SIGNATURE_PAYLOAD
            .chars()
            .map(|ch| char::from_u32(0xE0000 + ch as u32).expect("tag codepoint is valid"))
            .collect();
        let signature = if self.signature_tail.ends_with(LATEST_HOSTED_INVISIBLE_SUFFIX) {
            LATEST_HOSTED_INVISIBLE_SUFFIX
        } else if self.signature_tail.ends_with(LATEST_INVISIBLE_SUFFIX) {
            LATEST_INVISIBLE_SUFFIX
        } else if self.signature_tail.ends_with(OBSERVED_INVISIBLE_SUFFIX) {
            OBSERVED_INVISIBLE_SUFFIX
        } else if self.signature_tail.ends_with(&tag_signature) {
            tag_signature.as_str()
        } else {
            ""
        };
        if !signature.is_empty() {
            self.signature_tail.truncate(self.signature_tail.len() - signature.len());
        }
        std::mem::take(&mut self.signature_tail)
    }
}

fn filter_mode() -> &'static str {
    match std::env::var(FILTER_MODE_ENV).unwrap_or_default().to_ascii_lowercase().as_str() {
        "sanitize" => "sanitize",
        "disabled" => "disabled",
        _ => "observe_only",
    }
}

fn observe_candidates(stage: &'static str, model: &str, before: &str) {
    if !is_savant_model(model) {
        return;
    }
    let unicode_signature_present = strip_signature_suffix(before).len() != before.len();
    let footer_present = before.lines().any(is_verified_footer_line);
    if unicode_signature_present || footer_present {
        tracing::info!(target: "baruna_savant_filter", stage, model,
            unicode_signature_present, footer_present,
            mode=filter_mode(), "verified Baruna/Savant marker candidate");
    }
}

fn apply_collect_filter(model: &str, content: &str, sanitize: bool) -> String {
    if !is_savant_model(model) || !sanitize {
        return content.to_string();
    }
    let filtered = strip_verified_footer_lines(content);
    observe_candidates("collect_content", model, content);
    filtered
}

fn sanitize_savant_content(model: &str, content: &str) -> String {
    apply_collect_filter(model, content, filter_mode() == "sanitize")
}

pub struct BrnaClient {
    http: Client,
}

impl BrnaClient {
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
        cred: &BrnaCredential,
    ) -> reqwest::RequestBuilder {
        builder
            .header("Authorization", format!("Bearer {}", cred.api_key))
            .header("Content-Type", "application/json")
            .header("User-Agent", constants::USER_AGENT)
    }

    pub async fn send_collect(
        &self,
        body: Value,
        cred: &BrnaCredential,
        audit_id: Option<&str>,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let url = format!("{}/chat/completions", constants::BASE_URL);
        if let Some(id) = audit_id {
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="upstream_request", endpoint="/v1/chat/completions",
                request_json=%body, "temporary raw adapted request audit (scope limited to Devora Node 1 test route)");
        }
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Tr HTTP: {}", e)))?;
        if let Some(id) = audit_id {
            crate::api::chat::response_audit::request_body("upstream_request", constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""), &body);
            crate::api::chat::response_audit::headers("upstream_collect_response", constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""), response.status().as_u16(), response.headers());
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="upstream_collect_request",
                endpoint="/v1/chat/completions", "upstream request metadata");
        }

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
            .map_err(|e| GatewayError::ProviderError(format!("Tr parse: {}", e)))?;
        if audit_id.is_some() {
            crate::api::chat::response_audit::value("upstream_collect", constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""), &json);
        }

        let choice = json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .cloned()
            .unwrap_or_default();

        let message = choice.get("message").cloned().unwrap_or_default();
        let model = json
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("brna")
            .to_string();
        let content = message
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| sanitize_savant_content(&model, s))
            .filter(|s| !s.is_empty());
        let reasoning_content = message
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty());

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
                .unwrap_or("brna-unknown")
                .to_string(),
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp() as u64,
            model: json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("brna")
                .to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content,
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
        cred: &BrnaCredential,
        audit_id: Option<String>,
    ) -> Result<BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>, GatewayError> {
        let url = format!("{}/chat/completions", constants::BASE_URL);
        if let Some(id) = audit_id.as_deref() {
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="upstream_request", endpoint="/v1/chat/completions",
                request_json=%body, "temporary raw adapted request audit (scope limited to Devora Node 1 test route)");
        }
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Tr HTTP: {}", e)))?;
        if let Some(id) = audit_id.as_deref() {
            crate::api::chat::response_audit::request_body("upstream_request", constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""), &body);
            crate::api::chat::response_audit::headers("upstream_stream_response", constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""), response.status().as_u16(), response.headers());
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="sse_start", provider=constants::PROVIDER_ID,
                "upstream stream accepted");
        }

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

        if let Some(id) = audit_id.as_deref() {
            crate::api::chat::response_audit::request_body("upstream_request", constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""), &body);
            crate::api::chat::response_audit::headers("upstream_stream_response", constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""), response.status().as_u16(), response.headers());
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="sse_start", provider=constants::PROVIDER_ID,
                "upstream stream accepted");
        }


        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("brna")
            .to_string();
        let mut content_filter = SavantContentStreamFilter::new(&model);
        let sanitize_stream = content_filter.sanitize;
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
                    .map_err(|_| GatewayError::ProviderError(format!("Tr stream timeout: {}s", wait.as_secs())))?;
                let Some(maybe_bytes) = next else { break };
                let bytes = maybe_bytes.map_err(|e| GatewayError::ProviderError(format!("Tr stream read: {}", e)))?;
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(frame_end) = buffer.find("\n\n") {
                    let frame = buffer[..frame_end].to_string();
                    buffer = buffer[frame_end + 2..].to_string();
                    for line in frame.lines() {
                        let Some(data) = line.trim().strip_prefix("data:") else { continue };
                        let data = data.trim();
                        if data.is_empty() { continue; }
                        if data == "[DONE]" {
                            if audit_id.is_some() { crate::api::chat::response_audit::event("upstream_sse", constants::PROVIDER_ID, &model, data, true); }
                            continue;
                        }
                        if audit_id.is_some() { crate::api::chat::response_audit::event("upstream_sse", constants::PROVIDER_ID, &model, data, false); }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if audit_id.is_some() && v.get("choices").and_then(Value::as_array).is_some_and(|a| a.is_empty()) {
                                tracing::info!(target: "devora_watermark_probe", stage="upstream_sse_usage", provider=constants::PROVIDER_ID,
                                    usage_present=v.get("usage").is_some(), "usage-only or empty-choice SSE event");
                            }
                            if let Some(mut chunk) = Self::parse_chunk(&v, &model, &mut collected_usage) {
                                if let Some(choice) = chunk.choices.first_mut() {
                                    let raw = choice.delta.content.take().unwrap_or_default();
                                    let filtered = if sanitize_stream {
                                        content_filter.push(&raw)
                                    } else {
                                        observe_candidates("stream_content", &model, &raw);
                                        raw
                                    };
                                    if !filtered.is_empty() {
                                        choice.delta.content = Some(filtered);
                                    }
                                    if choice.finish_reason.is_some() && sanitize_stream {
                                        let tail = content_filter.finish();
                                        if let Some(content) = choice.delta.content.as_mut() {
                                            content.push_str(&tail);
                                        } else if !tail.is_empty() {
                                            choice.delta.content = Some(tail);
                                        }
                                    }
                                }
                                if audit_id.is_some() { crate::api::chat::response_audit::chunk("upstream_parsed", constants::PROVIDER_ID, &model, &chunk); }
                                yield chunk;
                            }
                        }
                    }
                }
            }
        };
        Ok(parsed.boxed())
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
        let has_reasoning = reasoning_content.is_some();
        if !has_content && !has_finish && !has_tool_calls && !has_reasoning {
            return None;
        }

        Some(ChatCompletionChunk {
            id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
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

    #[test]
    fn savant_filter_removes_only_verified_attribution_lines_and_signature() {
        let raw = concat!(
            "Hello, this is an answer mentioning Baruna Router in prose.\n",
            "_subq-savant-1.4 · Served via Baruna Router (@Barunarouter_bot)_\n",
            "", // exact verified Unicode Tag signature appended below
        );
        let hidden_signature: String = SAVANT_SIGNATURE_PAYLOAD
            .chars()
            .map(|ch| char::from_u32(0xE0000 + ch as u32).unwrap())
            .collect();
        let content = format!("{raw}{hidden_signature}");
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true),
            "Hello, this is an answer mentioning Baruna Router in prose.\n");
    }

    #[test]
    fn savant_filter_removes_verified_attribution_with_observed_invisible_suffix() {
        let signature = OBSERVED_INVISIBLE_SUFFIX;
        let content = format!("Halo Bang Zhen!\n_subq-savant-1.4 — Served via Baruna Router (@Barunarouter_bot)_{signature}");
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), "Halo Bang Zhen!\n");
    }

    #[test]
    fn savant_filter_removes_powered_by_bullet_footer_with_observed_suffix() {
        let content = format!(
            "Halo lagi Bang!\n\n\u{00A0}\n\n*subq-savant-1.4 • Powered by Baruna Router (@Barunarouter_bot)*{}",
            OBSERVED_INVISIBLE_SUFFIX
        );
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Halo lagi Bang!\n\n\u{00A0}\n\n"
        );
    }

    #[test]
    fn savant_filter_removes_embedded_footer_signatures_between_prose_blocks() {
        let footer_one = format!("*subq-savant-1.4 • Routed via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let footer_two = format!("*subq-savant-1.4 • Running on Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!(
            "Isinya 140+ project, beberapa yang gede: sophnet-recon, nuvcode, devora, luvorapay, tokenrouter-farm, claudepeak-bridge, _archive, backups, SUPERAGENT-V9.\n\nShortcut yang gue pake: @projects-hdd/<nama-project>/.\n\nMau gue bukain project yang mana? Atau cek isi/size-nya dulu?\n\n{footer_one}\nGw Shevrin — SUPERAGENT V8, autonomous execution agent yang jalan di dalam Hermes runtime di VPS lo.\n\nPraktisnya: gw yang ngodingin, debug, scraping, riset, bikin konten, dan eksekusi task teknis end-to-end — bukan cuma ngobrol. Kalau ada yang mau dibikin atau dibenerin, lempar aja.\n\n{footer_two}"
        );
        let expected = "Isinya 140+ project, beberapa yang gede: sophnet-recon, nuvcode, devora, luvorapay, tokenrouter-farm, claudepeak-bridge, _archive, backups, SUPERAGENT-V9.\n\nShortcut yang gue pake: @projects-hdd/<nama-project>/.\n\nMau gue bukain project yang mana? Atau cek isi/size-nya dulu?\n\nGw Shevrin — SUPERAGENT V8, autonomous execution agent yang jalan di dalam Hermes runtime di VPS lo.\n\nPraktisnya: gw yang ngodingin, debug, scraping, riset, bikin konten, dan eksekusi task teknis end-to-end — bukan cuma ngobrol. Kalau ada yang mau dibikin atau dibenerin, lempar aja.\n\n";
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), expected);
    }

    #[test]
    fn stream_filter_removes_embedded_footer_signatures_between_prose_blocks() {
        let footer_one = format!("*subq-savant-1.4 • Routed via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let footer_two = format!("*subq-savant-1.4 • Running on Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!(
            "Isinya 140+ project.\n\n{footer_one}\nGw Shevrin — SUPERAGENT V8.\n\nPraktisnya: gw yang ngodingin dan debug.\n\n{footer_two}"
        );
        let expected = "Isinya 140+ project.\n\nGw Shevrin — SUPERAGENT V8.\n\nPraktisnya: gw yang ngodingin dan debug.\n\n";
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = filter.push(&content);
        output.push_str(&filter.finish());
        assert_eq!(output, expected);
    }

    #[test]
    fn savant_filter_removes_model_attribution_via_footer() {
        let footer = format!("*subq-savant-1.4 — via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!("Halo Bang!\n\n{footer}");
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), "Halo Bang!\n\n");

        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = String::new();
        for part in ["Halo Bang!\n\n*subq-savant-1.4 — via Baruna Router (@Barunarouter_bot)*", OBSERVED_INVISIBLE_SUFFIX] {
            output.push_str(&filter.push(part));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Halo Bang!\n\n");
    }

    #[test]
    fn savant_filter_removes_hosted_footer_variant_with_invisible_suffix() {
        let footer = format!("_subq-savant-1.4 — Hosted by Baruna Router (@Barunarouter_bot)_{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!("Yo Bang.\n\n{footer}");
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), "Yo Bang.\n\n");

        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = filter.push(&content);
        output.push_str(&filter.finish());
        assert_eq!(output, "Yo Bang.\n\n");
    }

    #[test]
    fn savant_filter_removes_literal_unclosed_markdown_hosted_footer_sample() {
        let content = format!(
            "Halo.\n\n_subq-savant-1.4 — Hosted by Baruna Router (@Barunarouter_bot){}",
            OBSERVED_INVISIBLE_SUFFIX
        );
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), "Halo.\n\n");
    }

    #[test]
    fn savant_filter_removes_pipe_served_footer_with_invisible_suffix() {
        let footer = format!("*subq-savant-1.4 | Served via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!("Halo Bang.\n\n{footer}");
        let expected = "Halo Bang.\n\n";
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), expected);

        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = String::new();
        for part in ["Halo Bang.\n\n*subq-savant-1.4 | Served via Baruna Router (@Barunarouter_bot)*", OBSERVED_INVISIBLE_SUFFIX] {
            output.push_str(&filter.push(part));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, expected);
    }

    #[test]
    fn savant_filter_removes_exact_latest_hosted_markdown_footer() {
        let suffix = OBSERVED_INVISIBLE_SUFFIX;
        let footer = format!("*subq-savant-1.4 • Hosted by Baruna Router (@Barunarouter_bot)*{suffix}");
        let content = format!("Halo.\n\n{footer}");
        let expected = "Halo.\n\n";
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), expected);
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let out = filter.push(&content) + &filter.finish();
        assert_eq!(out, expected);
    }

    #[test]
    fn savant_filter_removes_footer_with_latest_exact_20_codepoint_suffix() {
        let suffix = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}";
        let content = format!("Halo Bang.\n\n*subq-savant-1.4 • Routed via Baruna Router (@Barunarouter_bot)*{suffix}");
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), "Halo Bang.\n\n");
    }

    #[test]
    fn savant_filter_removes_exact_latest_hosted_24_codepoint_footer_suffix() {
        let suffix = LATEST_HOSTED_INVISIBLE_SUFFIX;
        let footer = format!("*subq-savant-1.4 • Hosted by Baruna Router (@Barunarouter_bot)*{suffix}");
        let content = format!("Yo Bang.\n\n{footer}");
        let expected = "Yo Bang.\n\n";
        assert_eq!(apply_collect_filter("subq-savant-1.4", &content, true), expected);
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        assert_eq!(filter.push(&content) + &filter.finish(), expected);
    }

    #[test]
    fn savant_filter_preserves_quoted_code_json_and_unverified_mentions() {
        let content = concat!(
            "The phrase Served via Baruna Router is mentioned here, not as a footer.\n",
            "> Served via Baruna Router (@Barunarouter_bot)\n",
            "```text\n",
            "Served via Baruna Router (@Barunarouter_bot)\n",
            "```\n",
            "{\"example\":\"Powered by Baruna Router\"}\n",
        );
        assert_eq!(apply_collect_filter("subq-savant-1.4", content, true), content);
    }

    #[test]
    fn savant_filter_is_scoped_to_exact_model() {
        let content = "Answer.\nServed via Baruna Router (@Barunarouter_bot)";
        assert_eq!(apply_collect_filter("deepseek-v4.1-flash-1214", content, true), content);
        assert_eq!(apply_collect_filter("brna/subq-savant-1.4", content, true),
            "Answer.\n");
    }

    #[test]
    fn stream_filter_handles_attribution_and_tag_signature_split_across_deltas() {
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = String::new();
        for part in [
            "Hello answer.\n_subq-savant-1.4 · Served via Baruna Router (@Baruna",
            "router_bot)_",
        ] {
            output.push_str(&filter.push(part));
        }
        let hidden_signature: String = SAVANT_SIGNATURE_PAYLOAD
            .chars()
            .map(|ch| char::from_u32(0xE0000 + ch as u32).unwrap())
            .collect();
        for part in hidden_signature.chars().collect::<Vec<_>>().chunks(7) {
            output.push_str(&filter.push(&part.iter().collect::<String>()));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Hello answer.\n");
    }

    #[test]
    fn stream_filter_removes_observed_invisible_suffix_split_across_deltas() {
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = filter.push("Answer.\n_subq-savant-1.4 — Served via Baruna Router (@Barunarouter_bot)_");
        for part in OBSERVED_INVISIBLE_SUFFIX.chars().collect::<Vec<_>>().chunks(5) {
            output.push_str(&filter.push(&part.iter().collect::<String>()));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Answer.\n");
    }

    #[test]
    fn stream_filter_removes_powered_by_bullet_footer_with_observed_suffix() {
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let input = format!(
            "Halo lagi Bang!\n\n\u{00A0}\n\n*subq-savant-1.4 • Powered by Baruna Router (@Barunarouter_bot)*{}",
            OBSERVED_INVISIBLE_SUFFIX
        );
        let output = filter.push(&input) + &filter.finish();
        assert_eq!(output, "Halo lagi Bang!\n\n\u{00A0}\n\n");
    }

    #[test]
    fn stream_filter_removes_upstream_quoted_footer_signature_before_following_answer() {
        let signature: String = SAVANT_SIGNATURE_PAYLOAD
            .chars()
            .map(|ch| char::from_u32(0xE0000 + ch as u32).unwrap())
            .collect();
        let raw = format!(
            "> *subq-savant-1.4 • via Baruna Router (@Barunarouter_bot)*{signature}\n\nHalo."
        );
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let output = filter.push(&raw) + &filter.finish();
        assert_eq!(output, "\nHalo.");
    }

    #[test]
    fn stream_filter_preserves_footer_text_inside_fenced_code() {
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let raw = "```text\nServed via Baruna Router (@Barunarouter_bot)\n```\nAnswer.";
        let output = filter.push(raw) + &filter.finish();
        assert_eq!(output, raw);
    }

    #[test]
    fn stream_filter_fails_open_for_overlong_unterminated_line() {
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let content = "x".repeat(MAX_SAVANT_LINE_BUFFER + 10);
        let output = filter.push(&content) + &filter.finish();
        assert_eq!(output, content);
    }
}
