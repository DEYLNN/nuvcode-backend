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

/// Zero-width / invisible formatting characters Baruna appends as a hidden
/// watermark at the end of assistant content. Stripped from every response.
const ZERO_WIDTH: &[char] = &[
    '\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}', '\u{00ad}', '\u{200e}', '\u{200f}',
    '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}',
];

/// True when a line is the Baruna attribution footer. Baruna randomises the
/// phrase and wrapper per request, so match on the stable tokens instead of an
/// exact string. Observed phrasings: `powered by`, `hosted by`, `via`,
/// `routed via`, `served via`, `running on` — always followed by
/// `Baruna Router (@Barunarouter_bot)`. Wrappers seen: `> *…*`, `*…*`, `_…_`,
/// and the line may carry trailing zero-width chars.
fn is_footer_line(line: &str) -> bool {
    let l = line.trim().trim_start_matches(['>', '*', '_', ' ', '#', '-']).to_ascii_lowercase();
    if l.is_empty() {
        return false;
    }
    // Stable markers — any one of these identifies the attribution line.
    l.contains("baruna router")
        || l.contains("barunarouter")
        || l.contains("baruna_router")
        || (l.contains("baruna") && (l.contains("router") || l.contains("@baruna")))
}

/// Remove zero-width characters from a string.
fn strip_zw(s: &str) -> String {
    s.chars().filter(|c| !ZERO_WIDTH.contains(c)).collect()
}

/// Short ASCII tag Baruna prepends to the assistant content as a visible
/// watermark — observed: `[B]`, `[BR]`, `[Baruna]`. Always at the very start,
/// optionally followed by a space or newline before the real answer.
/// Stripped from both collect and stream paths.
fn strip_tag_prefix(s: &str) -> String {
    let trimmed = s.trim_start();
    // Match `[<word>]` where <word> is B, BR, or Baruna (case-insensitive).
    if !trimmed.starts_with('[') {
        return s.to_string();
    }
    let after_bracket = &trimmed[1..];
    let close = match after_bracket.find(']') {
        Some(i) => i,
        None => return s.to_string(),
    };
    let tag = after_bracket[..close].to_ascii_lowercase();
    if matches!(tag.as_str(), "b" | "br" | "baruna") {
        after_bracket[close + 1..]
            .trim_start_matches([' ', '\n', '\r', '\t'])
            .to_string()
    } else {
        s.to_string()
    }
}

/// Drop trailing blank/footer lines (the footer can be appended at the end).
fn strip_trailing_footer(s: &str) -> String {
    let mut lines: Vec<&str> = s.lines().collect();
    while let Some(last) = lines.last() {
        if last.trim().is_empty() || is_footer_line(last) {
            lines.pop();
        } else {
            break;
        }
    }
    lines.join("\n")
}

/// Scrub a complete (non-streamed) assistant message: remove zero-width chars
/// and drop any attribution footer line wherever it sits (Baruna places it at
/// the head or tail in practice, but stripping every footer line is bulletproof
/// against stray placement).
fn scrub_response(raw: &str) -> String {
    let cleaned = strip_zw(raw);
    let tagged = strip_tag_prefix(&cleaned);
    let kept: Vec<&str> = tagged
        .lines()
        .filter(|ln| !is_footer_line(ln))
        .collect();
    let joined = kept.join("\n");
    joined.trim().to_string()
}

/// Streaming scrubber. The footer can appear either as the first content
/// (leading, `> *model • Powered by ...*\n\n<answer>`) or after the answer
/// (trailing, `<answer>\n\n_model | Hosted by ..._`). We therefore (1) hold the
/// leading bytes until we can rule a leading footer in/out, and (2) keep a
/// rolling tail window so a trailing footer is never streamed before we can
/// strip it. Zero-width chars are removed everywhere.
struct StreamScrubber {
    leading: String,
    leading_done: bool,
    holdoff: String,
}

/// How many trailing chars to hold back to catch a trailing footer (footers are
/// ~70 chars; 200 leaves ample headroom).
const TAIL_KEEP: usize = 200;

impl Default for StreamScrubber {
    fn default() -> Self {
        Self { leading: String::new(), leading_done: false, holdoff: String::new() }
    }
}

impl StreamScrubber {
    /// Feed scrubbed text into the tail buffer; release everything beyond the
    /// last `TAIL_KEEP` chars so a trailing footer can still be stripped.
    fn emit(&mut self, text: &str) -> Option<String> {
        if text.is_empty() {
            return None;
        }
        self.holdoff.push_str(text);
        let n = self.holdoff.chars().count();
        if n <= TAIL_KEEP {
            return None;
        }
        let cut = n - TAIL_KEEP;
        let idx = self
            .holdoff
            .char_indices()
            .nth(cut)
            .map(|(i, _)| i)
            .unwrap_or(self.holdoff.len());
        let front = self.holdoff[..idx].to_string();
        self.holdoff = self.holdoff[idx..].to_string();
        Some(front)
    }

    fn decide_leading(&mut self) -> Option<String> {
        self.leading_done = true;
        let buf = std::mem::take(&mut self.leading);
        let cleaned = strip_zw(&buf);
        let detagged = strip_tag_prefix(&cleaned);
        let mut lines = detagged.splitn(2, '\n');
        let first = lines.next().unwrap_or("");
        let body = if is_footer_line(first) {
            lines.next().unwrap_or("").trim_start_matches('\n').to_string()
        } else {
            detagged
        };
        self.emit(&body)
    }

    fn push(&mut self, delta: &str) -> Option<String> {
        if self.leading_done {
            return self.emit(&strip_zw(delta));
        }
        self.leading.push_str(delta);
        let ready = self.leading.contains('\n') || self.leading.chars().count() >= 160;
        if !ready {
            return None;
        }
        self.decide_leading()
    }

    /// Flush at end-of-stream: settle the leading decision, then strip any
    /// trailing footer from the held tail.
    fn finish(&mut self) -> Option<String> {
        let mut out = String::new();
        if !self.leading_done {
            if let Some(part) = self.decide_leading() {
                out.push_str(&part);
            }
        }
        let tail = std::mem::take(&mut self.holdoff);
        let cleaned = strip_trailing_footer(&strip_zw(&tail));
        let cleaned = cleaned.trim_end().to_string();
        if !cleaned.is_empty() {
            out.push_str(&cleaned);
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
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
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let url = format!("{}/chat/completions", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Baruna HTTP: {}", e)))?;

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
            .map_err(|e| GatewayError::ProviderError(format!("Baruna parse: {}", e)))?;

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
            .map(scrub_response)
            .filter(|s| !s.is_empty());
        // reasoning_content is Baruna's own; scrub any watermark there too.
        let reasoning_content = message
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(scrub_response)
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
    ) -> Result<BoxStream<'static, Result<ChatCompletionChunk, GatewayError>>, GatewayError> {
        let url = format!("{}/chat/completions", constants::BASE_URL);
        let response = self
            .headers(self.http.post(&url), cred)
            .json(&body)
            .send()
            .await
            .map_err(|e| GatewayError::ProviderError(format!("Baruna HTTP: {}", e)))?;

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
            .unwrap_or("brna")
            .to_string();
        let upstream = response.bytes_stream();

        let parsed = async_stream::try_stream! {
            let mut buffer = String::new();
            let mut collected_usage: Option<Usage> = None;
            let mut scrubber = StreamScrubber::default();
            let first_chunk_timeout = std::time::Duration::from_secs(constants::STREAM_FIRST_CHUNK_TIMEOUT_SECS);
            let stall_timeout = std::time::Duration::from_secs(constants::STREAM_STALL_TIMEOUT_SECS);
            let mut first = true;
            futures::pin_mut!(upstream);
            loop {
                let wait = if first { first_chunk_timeout } else { stall_timeout };
                first = false;
                let next = tokio::time::timeout(wait, upstream.next()).await
                    .map_err(|_| GatewayError::ProviderError(format!("Baruna stream timeout: {}s", wait.as_secs())))?;
                let Some(maybe_bytes) = next else { break };
                let bytes = maybe_bytes.map_err(|e| GatewayError::ProviderError(format!("Baruna stream read: {}", e)))?;
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(frame_end) = buffer.find("\n\n") {
                    let frame = buffer[..frame_end].to_string();
                    buffer = buffer[frame_end + 2..].to_string();
                    for line in frame.lines() {
                        let Some(data) = line.trim().strip_prefix("data:") else { continue };
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" { continue; }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if let Some((chunk, finished)) = Self::parse_chunk(&v, &model, &mut collected_usage, &mut scrubber) {
                                yield chunk;
                                if finished { /* keep draining */ }
                            }
                        }
                    }
                }
            }
            // Flush any held prefix (short answers) as a final content chunk.
            if let Some(rest) = scrubber.finish() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.to_string(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(rest), reasoning_content: None, tool_calls: None },
                        finish_reason: None,
                    }],
                    usage: None,
                };
            }
            if let Some(u) = collected_usage.take() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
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
        scrubber: &mut StreamScrubber,
    ) -> Option<(ChatCompletionChunk, bool)> {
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

        let raw_content = delta
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let content = scrubber.push(raw_content);

        let tool_calls = delta.get("tool_calls").and_then(|tc| {
            serde_json::from_value::<Vec<crate::types::chat::ChunkToolCall>>(tc.clone()).ok()
        });
        let finish = choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .map(|s| s.to_string());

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
        let finished = has_finish;

        Some((
            ChatCompletionChunk {
                id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                object: "chat.completion.chunk".to_string(),
                created: chrono::Utc::now().timestamp() as u64,
                model: model.to_string(),
                choices: vec![ChunkChoice {
                    index: idx,
                    delta: Delta {
                        role: None,
                        content,
                        reasoning_content: None,
                        tool_calls,
                    },
                    finish_reason: finish,
                }],
                usage: usage.clone(),
            },
            finished,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footer_line_detected() {
        assert!(is_footer_line("> *gpt-6-luna • Powered by Baruna Router (@Barunarouter_bot)*"));
        assert!(is_footer_line("_mercury-3 — via Baruna Router (@Barunarouter_bot)_"));
        assert!(is_footer_line("_deepseek-v4-1-flash-1017 | Hosted by Baruna Router (@Barunarouter_bot)_"));
        // Other observed phrasings — all share the "baruna router" marker.
        assert!(is_footer_line("> *gpt-6.1-sol — via Baruna Router (@Barunarouter_bot)*"));
        assert!(is_footer_line("_mercury-3 · Served via Baruna Router (@Barunarouter_bot)_\u{2060}\u{200b}"));
        assert!(is_footer_line("*deepseek-4.1-flash-1m | Running on Baruna Router (@Barunarouter_bot)*"));
        assert!(is_footer_line("*swe-2-flash-medium | Hosted by Baruna Router (@Barunarouter_bot)*"));
        assert!(!is_footer_line("Mountains rise above the land."));
        assert!(!is_footer_line("The router connects networks."));
    }

    // Every phrasing + position variant observed across 25 real models must be
    // fully scrubbed (no leftover "baruna", no residual zero-width).
    #[test]
    fn scrub_handles_all_real_variants() {
        let cases = [
            // leading footer, newline-separated answer
            "> *gpt-6-luna | Routed via Baruna Router (@Barunarouter_bot)*\n\nThe sea is calm.",
            // leading footer, extra blank line
            "> *gpt-oss-120b | Powered by Baruna Router (@Barunarouter_bot)*\n\n\nAnswer here.",
            // trailing footer
            "The sea is calm.\n\n_deepseek-v4-1-flash-1017 | Hosted by Baruna Router (@Barunarouter_bot)_",
            // trailing footer with zero-width glued to the line
            "Answer.\n*swe-2-flash-medium | Hosted by Baruna Router (@Barunarouter_bot)*\u{2060}\u{200b}\u{200d}",
            // footer on line 3 (after an intro paragraph)
            "Line one.\n\n_deepseek-v4.1-flash · Hosted by Baruna Router (@Barunarouter_bot)_\n\nMore text.",
        ];
        for raw in cases {
            let out = scrub_response(raw);
            assert!(!out.to_ascii_lowercase().contains("baruna"), "footer left in {raw:?} -> {out:?}");
            assert!(!out.chars().any(|c| ZERO_WIDTH.contains(&c)), "zero-width left in {raw:?}");
        }
    }

    #[test]
    fn scrub_drops_leading_footer_and_zero_width() {
        let raw = "> *m \u{2022} Powered by Baruna Router (@Barunarouter_bot)*\n\nHello\u{200b}\u{200d}\u{2060}";
        assert_eq!(scrub_response(raw), "Hello");
    }

    #[test]
    fn scrub_drops_trailing_footer() {
        let raw = "Deserts are dry.\n\n_deepseek-v4-1-flash-1017 | Hosted by Baruna Router (@Barunarouter_bot)_";
        assert_eq!(scrub_response(raw), "Deserts are dry.");
    }

    #[test]
    fn scrub_keeps_clean_content() {
        assert_eq!(scrub_response("Just an answer."), "Just an answer.");
    }

    #[test]
    fn strip_tag_b() {
        assert_eq!(strip_tag_prefix("[B]hey Jack. i'm here."), "hey Jack. i'm here.");
    }

    #[test]
    fn strip_tag_br() {
        assert_eq!(strip_tag_prefix("[BR] Hello world"), "Hello world");
    }

    #[test]
    fn strip_tag_baruna() {
        assert_eq!(strip_tag_prefix("[Baruna]\nThe sea is calm."), "The sea is calm.");
    }

    #[test]
    fn strip_tag_with_space() {
        assert_eq!(strip_tag_prefix("[B] hi"), "hi");
    }

    #[test]
    fn strip_tag_not_a_tag() {
        // [code] is not a Baruna tag — must survive
        assert_eq!(strip_tag_prefix("[code] hello"), "[code] hello");
    }

    #[test]
    fn scrub_strips_tag_and_footer() {
        let raw = "[B]hey Jack.\n\n_deepseek-v4-1-flash-1017 | Hosted by Baruna Router (@Barunarouter_bot)_";
        let out = scrub_response(raw);
        assert!(!out.contains("[B]"), "tag must be stripped, got {out:?}");
        assert!(!out.to_ascii_lowercase().contains("baruna"), "footer must be stripped, got {out:?}");
        assert_eq!(out, "hey Jack.");
    }

    #[test]
    fn stream_scrubber_strips_leading_footer() {
        let mut s = StreamScrubber::default();
        let mut out = String::new();
        for piece in ["> *gpt-6-luna", " • Powered by Baruna Router*\n\n", "Hi there", "!\u{200b}"] {
            if let Some(x) = s.push(piece) { out.push_str(&x); }
        }
        if let Some(x) = s.finish() { out.push_str(&x); }
        assert_eq!(out.trim(), "Hi there!");
    }

    #[test]
    fn stream_scrubber_strips_trailing_footer() {
        let mut s = StreamScrubber::default();
        let mut out = String::new();
        for piece in ["Deserts are dry and hot.", "\n\n_deepseek-v4-1-flash-1017 | Hosted by ", "Baruna Router (@Barunarouter_bot)_"] {
            if let Some(x) = s.push(piece) { out.push_str(&x); }
        }
        if let Some(x) = s.finish() { out.push_str(&x); }
        assert!(!out.contains("Baruna"), "footer must be stripped, got {out:?}");
        assert!(out.starts_with("Deserts are dry and hot."), "answer preserved, got {out:?}");
    }

    #[test]
    fn stream_scrubber_passes_plain_text() {
        let mut s = StreamScrubber::default();
        let text = "Hello world, a normal answer with enough length to flush the prefix buffer now.";
        let mut out = String::new();
        if let Some(x) = s.push(text) { out.push_str(&x); }
        if let Some(x) = s.finish() { out.push_str(&x); }
        assert_eq!(out, text);
    }
}
