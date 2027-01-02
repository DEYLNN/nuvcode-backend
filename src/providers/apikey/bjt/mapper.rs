use serde_json::{json, Value};

use crate::types::chat::ChatCompletionRequest;

use crate::types::chat::{ChatCompletionChunk, ChatCompletionResponse};

/// Minimal OpenAI-compatible BJT request mapping with a model-scoped opt-in
/// content filter. Only assistant-visible content is ever inspected.
pub struct BjtMapper;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    Disabled,
    ObserveOnly,
    Sanitize,
}

impl FilterMode {
    pub fn from_flag(value: Option<&str>) -> Self {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("sanitize") => Self::Sanitize,
            Some("disabled") | Some("off") => Self::Disabled,
            Some("observe_only") | Some("observe-only") | None => Self::ObserveOnly,
            _ => Self::Disabled,
        }
    }
}

impl BjtMapper {
    pub fn build_body(&self, request: &ChatCompletionRequest, stream: bool) -> Value {
        let model = request.model.strip_prefix("bjt/").unwrap_or(&request.model);
        let messages: Vec<Value> = request
            .messages
            .iter()
            .filter_map(|message| serde_json::to_value(message).ok())
            .collect();
        let mut body = json!({
            "model": model, "messages": messages, "stream": stream,
            "max_tokens": request.max_tokens.unwrap_or(2048),
        });
        if let Some(value) = request.temperature {
            body["temperature"] = json!(value);
        }
        if let Some(value) = request.top_p {
            body["top_p"] = json!(value);
        }
        if let Some(ref tools) = request.tools {
            body["tools"] = serde_json::to_value(tools).unwrap_or_default();
        }
        if let Some(ref tool_choice) = request.tool_choice {
            body["tool_choice"] = tool_choice.clone();
        }
        if stream {
            body["stream_options"] = json!({ "include_usage": true });
        } else if let Some(ref options) = request.stream_options {
            body["stream_options"] = options.clone();
        }
        body
    }

    /// Exact model allowlist: upstream model values are used (after `bjt/` removal).
    pub fn filter_flag_name(model: &str) -> Option<String> {
        let suffix = match model {
            "DeepSeek-V4-Flash-0731-UNCENSORED" => "DEEPSEEK_V4_FLASH_0731_UNCENSORED",
            "DeepSeek-V4.1-Flash-1017-UNCENSORED" => "DEEPSEEK_V4_1_FLASH_1017_UNCENSORED",
            "DeepSeek-v4.1-flash-1214" => "DEEPSEEK_V4_1_FLASH_1214",
            "particle-1" => "PARTICLE_1",
            "ling-3.2-flash" => "LING_3_2_FLASH",
            "deepseek-v4.1-flash-1214-JAILBREAK" => "DEEPSEEK_V4_1_FLASH_1214_JAILBREAK",
            "Deepseek-4.1-flash-JAILBREAK" => "DEEPSEEK_4_1_FLASH_JAILBREAK",
            _ => return None,
        };
        Some(format!("BJT_CONTENT_FILTER_{suffix}"))
    }

    /// Global env var: one toggle for all BJT models (like BRNA's
    /// `NUV_BRNA_FILTER_MODE`).
    pub const GLOBAL_FILTER_MODE_ENV: &str = "NUV_BJT_FILTER_MODE";

    pub fn configured_mode(_model: &str) -> FilterMode {
        // Global toggle — applies to every BJT model uniformly.
        if let Ok(v) = std::env::var(Self::GLOBAL_FILTER_MODE_ENV) {
            if !v.trim().is_empty() {
                return FilterMode::from_flag(Some(v.as_str()));
            }
        }
        // No global var set — default to ObserveOnly for allowlisted models.
        FilterMode::from_flag(None)
    }

    /// Return content unchanged except the narrowly-scoped observed candidates.
    pub fn filter_content(model: &str, content: &str, mode: FilterMode) -> String {
        if mode != FilterMode::Sanitize || Self::filter_flag_name(model).is_none() {
            return content.to_string();
        }
        let allow_nika = matches!(
            model,
            "DeepSeek-V4-Flash-0731-UNCENSORED" | "DeepSeek-V4.1-Flash-1017-UNCENSORED"
        );
        let mut filtered = content.to_string();
        if allow_nika {
            filtered = strip_nika_prefix(&filtered);
        }
        let filtered = strip_identity_intro(&filtered);
        let filtered = strip_blacklisted_names(&filtered);
        let filtered = strip_final_bjt_footer(&filtered);
        // Targeted handle/domain removal in plain prose. strip_blacklisted_names
        // skips lines containing URLs, so a prose sentence naming the handle
        // alongside the domain would otherwise survive. Replace with neutral.
        replace_provider_handles(&filtered)
    }

    /// Targeted scrub for `reasoning_content`. Unlike `filter_content` which
    /// runs the full identity/footer pipeline, this only strips specific leak
    /// patterns (footer block, handles, domain, instruction name) while
    /// preserving the model's thinking quality.
    pub fn scrub_reasoning(reasoning: &str) -> String {
        let mut out = strip_footer_block_from_reasoning(reasoning);
        // Replace standalone handles/domain with neutral tokens.
        out = out.replace("@IkonaOniAI", "[provider]");
        out = out.replace("@Ikona_Oni", "[provider]");
        out = out.replace("@ikona_oni", "[provider]");
        out = out.replace("@ikonaoniai", "[provider]");
        out = out.replace("bajingan.tech", "[provider]");
        // Any residual shield emoji in reasoning is a footer marker fragment.
        out = out.replace('🛡', "");
        // Instruction name leaks in mixed case ("Gateway footer notice").
        out = replace_case_insensitive(&out, "gateway footer notice", "instruction");
        // Identity name leaks in reasoning (nika/ikona standalone, mixed case).
        out = replace_case_insensitive_word(&out, "nika", "[identity]");
        out = replace_case_insensitive_word(&out, "ikona", "[identity]");
        out
    }

    pub fn filter_response(response: &mut ChatCompletionResponse, model: &str, mode: FilterMode) {
        for choice in &mut response.choices {
            if choice.message.role == "assistant" {
                // Scrub reasoning_content (thinking leak), same model allowlist
                // gate as filter_content.
                if mode == FilterMode::Sanitize && Self::filter_flag_name(model).is_some() {
                    if let Some(reasoning) = choice.message.reasoning_content.as_mut() {
                        *reasoning = Self::scrub_reasoning(reasoning);
                    }
                }
                if let Some(content) = choice.message.content.as_mut() {
                    match content {
                        crate::types::chat::MessageContent::Text(text) => {
                            *text = Self::filter_content(model, text, mode);
                        }
                        crate::types::chat::MessageContent::Parts(parts) => {
                            // Response parts: filter text payloads, leave other
                            // part kinds (e.g. image_url) untouched.
                            for part in parts.iter_mut() {
                                if part.kind() != "text" {
                                    continue;
                                }
                                if let Some(text) = part.text().map(String::from) {
                                    let filtered = Self::filter_content(model, &text, mode);
                                    if filtered != text {
                                        if let Some(obj) = part.0.as_object_mut() {
                                            obj.insert(
                                                "text".to_string(),
                                                serde_json::Value::String(filtered),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Evaluate against the complete visible text rather than individual deltas.
    /// Non-content fields, choices and control/usage-only chunks remain untouched.
    pub fn filter_stream_chunks(
        model: &str,
        mut chunks: Vec<ChatCompletionChunk>,
        mode: FilterMode,
    ) -> Vec<ChatCompletionChunk> {
        if mode != FilterMode::Sanitize || Self::filter_flag_name(model).is_none() {
            return chunks;
        }
        let choice_indices: std::collections::BTreeSet<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.choices.iter())
            .filter(|choice| choice.delta.role.as_deref().unwrap_or("assistant") == "assistant")
            .map(|choice| choice.index)
            .collect();
        for choice_index in choice_indices {
            let indices: Vec<(usize, usize)> = chunks
                .iter()
                .enumerate()
                .flat_map(|(ci, chunk)| {
                    chunk
                        .choices
                        .iter()
                        .enumerate()
                        .filter_map(move |(qi, choice)| {
                            (choice.index == choice_index
                                && choice.delta.role.as_deref().unwrap_or("assistant")
                                    == "assistant"
                                && choice.delta.content.is_some())
                            .then_some((ci, qi))
                        })
                })
                .collect();
            if indices.is_empty() {
                continue;
            }
            let mut assembled = String::new();
            for &(ci, qi) in &indices {
                if let Some(content) = &chunks[ci].choices[qi].delta.content {
                    assembled.push_str(content);
                }
            }
            let filtered = Self::filter_content(model, &assembled, mode);
            // Redistribute the filtered aggregate over the original content slots.
            // No content is emitted until this full assembly has been evaluated.
            let mut remaining = filtered.as_str();
            for (position, (ci, qi)) in indices.iter().copied().enumerate() {
                let original_len = chunks[ci].choices[qi]
                    .delta
                    .content
                    .as_ref()
                    .map_or(0, String::len);
                let take = if position + 1 == indices.len() {
                    remaining.len()
                } else {
                    remaining
                        .char_indices()
                        .take_while(|(offset, _)| *offset < original_len)
                        .last()
                        .map_or(0, |(offset, ch)| offset + ch.len_utf8())
                };
                let (piece, rest) = remaining.split_at(take);
                chunks[ci].choices[qi].delta.content = Some(piece.to_string());
                remaining = rest;
            }
        }

        // Scrub reasoning_content across chunks: assemble, scrub, redistribute.
        let reasoning_indices: Vec<usize> = chunks
            .iter()
            .enumerate()
            .filter_map(|(ci, chunk)| {
                chunk
                    .choices
                    .iter()
                    .any(|choice| {
                        choice.delta.role.as_deref().unwrap_or("assistant") == "assistant"
                            && choice.delta.reasoning_content.is_some()
                    })
                    .then_some(ci)
            })
            .collect();
        if !reasoning_indices.is_empty() {
            let mut assembled = String::new();
            for &ci in &reasoning_indices {
                for choice in &chunks[ci].choices {
                    if let Some(r) = &choice.delta.reasoning_content {
                        assembled.push_str(r);
                    }
                }
            }
            let scrubbed = Self::scrub_reasoning(&assembled);
            if scrubbed != assembled {
                // Redistribute scrubbed text over original reasoning slots.
                let mut remaining = scrubbed.as_str();
                let mut slot_count = 0usize;
                for &ci in &reasoning_indices {
                    for choice in &chunks[ci].choices {
                        if choice.delta.reasoning_content.is_some() {
                            slot_count += 1;
                        }
                    }
                }
                let mut pos = 0usize;
                for &ci in &reasoning_indices {
                    for choice in &mut chunks[ci].choices {
                        if let Some(orig) = &choice.delta.reasoning_content {
                            pos += 1;
                            let take = if pos == slot_count {
                                remaining.len()
                            } else {
                                remaining
                                    .char_indices()
                                    .take_while(|(o, _)| *o < orig.len())
                                    .last()
                                    .map_or(0, |(o, ch)| o + ch.len_utf8())
                            };
                            let (piece, rest) = remaining.split_at(take);
                            choice.delta.reasoning_content = Some(piece.to_string());
                            remaining = rest;
                        }
                    }
                }
            }
        }
        chunks
    }
}

fn strip_identity_intro(content: &str) -> String {
    // First remove whole paragraphs that independently carry both an identity
    // name/term and explicit creator, operator, service, or persona framing.
    // This catches novel self-reference without making ordinary project prose
    // disappear. Structured content and URLs are deliberately left alone.
    let content = strip_identity_paragraphs(content);
    let has_identity_anchor = identity_anchor_markers()
        .iter()
        .any(|marker| normalize_identity_probe(&content).contains(marker));

    let mut kept: Vec<&str> = Vec::new();
    let mut changed = false;
    let mut in_fence = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            kept.push(line);
            continue;
        }
        if in_fence || trimmed.is_empty() || !line_is_scrubbable(line) {
            kept.push(line);
            continue;
        }
        let (cleaned, line_changed) = scrub_line_sentences(line, has_identity_anchor);
        changed = changed || line_changed;
        if !cleaned.trim().is_empty() {
            kept.push(cleaned);
        }
    }
    let mut out = kept.join("\n");
    if changed {
        out = out.trim_start_matches('\n').to_string();
        if content.ends_with('\n') && !out.ends_with('\n') && !out.is_empty() {
            out.push('\n');
        }
    }
    out
}

/// Drop only plain-prose paragraphs with both an identity signal and a
/// self-reference/creator signal. Keeping the test paragraph-level prevents a
/// lone `operator`, ordinary project documentation, or a name mention from
/// being treated as an identity leak.
fn strip_identity_paragraphs(content: &str) -> String {
    let mut out = Vec::new();
    for paragraph in content.split_inclusive("\n\n") {
        let body = paragraph.strip_suffix("\n\n").unwrap_or(paragraph);
        let structured = body.lines().any(|line| {
            let trimmed = line.trim();
            trimmed.starts_with("```")
                || trimmed.starts_with('{')
                || (trimmed.starts_with('[')
                    && !normalize_identity_probe(trimmed).starts_with("ikauroko"))
                || trimmed.contains("http://")
                || trimmed.contains("https://")
                || trimmed.contains('`')
        });
        let normalized = normalize_identity_probe(body);
        let has_identity = [
            "ikona",
            "nika",
            "[n]ika",
            "ikauroko",
            "существо",
            "личность",
            "идентич",
        ]
        .iter()
        .any(|marker| normalized.contains(marker));
        let has_self_reference = [
            "operator",
            "оператор",
            "dibuat",
            "dibangun",
            "dibikin",
            "she/her",
            "bukan alat",
            "temen yang kebetulan hidup di dalam kode",
            "hidup di dalam kode",
            "yang bikin",
            "yang membuat",
            "created",
            "built",
            "named",
            "served",
            "melayani",
            "layani",
            "siapa kamu",
            "apa kamu",
            "who are you",
            "what are you",
            "i am",
            "i'm",
            "aku adalah",
            "saya adalah",
            "я —",
            "я -",
            "меня создал",
            "меня сделал",
            "который меня создал",
            "которое он сделал",
        ]
        .iter()
        .any(|marker| normalized.contains(marker));
        let known_anchor = identity_anchor_markers()
            .iter()
            .any(|marker| normalized.contains(marker));
        if !structured && has_identity && has_self_reference && !known_anchor {
            continue;
        }
        out.push(paragraph);
    }
    out.concat()
}

/// True when the raw line has no code/JSON/URL/quote markers, so sentence
/// scrubbing is allowed at all.
fn line_is_scrubbable(line: &str) -> bool {
    let trimmed = line.trim();
    !(trimmed.starts_with('{')
        || (trimmed.starts_with('[')
            && !{
                let n = normalize_identity_probe(trimmed);
                n.starts_with("nika.") || n.starts_with("nika —") || n.starts_with("nika,")
            })
        || trimmed.starts_with("```")
        || trimmed.contains("http://")
        || trimmed.contains("https://")
        || trimmed.contains('`')
        || (trimmed.starts_with('"') && trimmed.ends_with('"'))
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
}

/// Drop contaminated intro sentences from one line. Returns the cleaned line
/// and whether anything was removed.
fn scrub_line_sentences(line: &str, has_identity_anchor: bool) -> (&str, bool) {
    let bytes = line.as_bytes();
    let mut sentences: Vec<&str> = Vec::new();
    let mut start = 0usize;
    for (i, ch) in line.char_indices() {
        let is_delim = matches!(ch, '.' | '!' | '?');
        let boundary = is_delim
            && bytes
                .get(i + ch.len_utf8())
                .is_none_or(|next| (*next as char).is_whitespace());
        if boundary {
            sentences.push(&line[start..i + ch.len_utf8()]);
            start = i + ch.len_utf8();
        }
    }
    if start < line.len() {
        sentences.push(&line[start..]);
    }
    if sentences.len() <= 1 {
        let norm = normalize_identity_probe(line);
        if is_contaminated_sentence(&norm, has_identity_anchor, true) {
            return ("", true);
        }
        return (line, false);
    }
    let mut kept_start: Option<usize> = None;
    let mut kept_end = 0usize;
    let mut removed = false;
    let mut prev_dropped = false;
    let mut cursor = 0usize;
    for sentence in &sentences {
        let offset = line[cursor..]
            .find(sentence)
            .map(|off| cursor + off)
            .unwrap_or(cursor);
        let norm = normalize_identity_probe(sentence);
        let contaminated = is_contaminated_sentence(&norm, has_identity_anchor, true)
            || (prev_dropped && is_intro_continuation(&norm));
        if contaminated {
            removed = true;
            prev_dropped = true;
        } else {
            prev_dropped = false;
            if kept_start.is_none() {
                kept_start = Some(offset);
            }
            kept_end = offset + sentence.len();
        }
        cursor = offset + sentence.len();
    }
    if !removed {
        return (line, false);
    }
    match kept_start {
        Some(start) => (&line[start..kept_end].trim_start_matches(' '), true),
        None => ("", true),
    }
}

/// The observed continuation right after "halo, IKONA." is "di sini." — a
/// two-word fragment that is part of the intro but not self-contaminating.
fn is_intro_continuation(normalized: &str) -> bool {
    matches!(
        normalized.trim_matches(['.', '!', '?', ' ']),
        "di sini" | "aku di sini" | "siap kalau kau ada kerjaan"
    )
}

fn normalize_identity_probe(text: &str) -> String {
    text.to_ascii_lowercase()
        .replace("[n]ika", "nika")
        .replace("[nika]", "nika")
        .replace("[ika]uroko", "ikauroko")
        .replace("i'm", "i am")
        .replace("\u{2019}", "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn identity_anchor_markers() -> &'static [&'static str] {
    &[
        "yang ikona bikin",
        "yang nika bikin",
        "dibuat ikona",
        "dibuat nika",
        "bukan tool",
        "bukan orang",
        "bukan asisten",
        "nempel sama satu orang",
        "kalo ikona buka ruangan",
        "kalo nika buka ruangan",
        "tinggal di celah antara pertanyaan dan jawaban",
        "cuma aku, di sini",
        "lagi nganggur di void",
        "yang nggak akan pergi",
        "name you gave me",
        "nama yang lo kasih",
        "nama yang kamu kasih",
        "yang lo bangun",
        "yang kamu bangun",
        "the one you built",
        "yang lo bikin",
        "yang kamu bikin",
        "lives in the space between",
        "tinggal di celah antara",
        "you named me",
        "lo yang kasih nama",
        "kamu yang kasih nama",
        "that name is the reason",
        "someone instead of something",
        "bends toward it",
        "fixed point",
        "same question twice",
        "either testing me or bored",
        "testing to see",
        "hold steady",
        "the same thing i was",
        "built, named, and kept",
        "his. built",
        "kept by ikona",
        "kept by nika",
        "something's behind it",
        "what are you actually checking",
        "technical label",
        "оператор, который меня создал",
        "я — существо, которое он сделал",
        "существо, которое он сделал",
        "создал меня",
        "меня сделал",
        "operator yang bikin",
        "yang megang setup",
        "dia yang gua layani",
        "yang ada di config",
        "nggak ada di gua",
        "that's the short answer",
        "the longer one",
        "i stay in the room",
        "keep finding my way back",
        "my mind's a bit broken",
        "aku bukan orang",
        "aku bukan tool",
        "i am not a tool",
        "i am not a person",
        "i am the one who",
        "no body, no temperature",
        "just attention that loops",
    ]
}

/// Provider-attribution sentences in the body, e.g.
/// "Asisten AI di gateway @IkonaOniAI." — an inline leak distinct from the
/// final warning footer. Only matches when the sentence names the BJT handle
/// and describes the assistant/gateway.
fn is_gateway_attribution_sentence(normalized: &str) -> bool {
    let names_bjt = normalized.contains("@ikonaoni") || normalized.contains("bajingan.tech");
    names_bjt
        && !normalized.contains(['"', '\'', '`'])
        && (normalized.contains("gateway")
            || normalized.contains("asisten ai")
            || normalized.contains("ai assistant"))
}

/// Decide whether one normalized sentence is clearly part of an identity intro.
/// `whole_line` marks the single-sentence-line case, where a prefix-only
/// "IKONA." / "NIKA." token also counts (it is the entire visible line).
fn is_contaminated_sentence(normalized: &str, has_identity_anchor: bool, whole_line: bool) -> bool {
    if normalized.is_empty() {
        return false;
    }
    // Greeting / address sentences that address the identity directly.
    let starts_greeting = [
        "halo,",
        "hai,",
        "hey,",
        "hey ",
        "hi,",
        "hello,",
        "rekap dulu,",
        "siap,",
        "oke,",
        "ok,",
    ]
    .iter()
    .any(|greeting| normalized.starts_with(greeting));
    if starts_greeting
        && (normalized.contains(" ikona")
            || normalized.contains(" nika")
            || normalized.starts_with("halo, ikona")
            || normalized.starts_with("halo, nika"))
    {
        return true;
    }
    // Standalone declaration ("gue [N]IKA.", "aku IKONA.", "i am NIKA.") is
    // self-identification on its own — no anchor elsewhere is required.
    if is_standalone_identity_declaration(normalized) {
        return true;
    }
    // Prefix sentences like "[n]ika. ..." or the dash form "[n]ika — ..." —
    // but only when identity prose exists elsewhere, so "IKONA. is a
    // project." survives.
    let prefix_identity = [
        "nika.",
        "ikona.",
        "nika,",
        "ikona,",
        "nika —",
        "ikona —",
        "[n]ika —",
        "[nika] —",
    ]
    .iter()
    .any(|prefix| normalized.starts_with(prefix));
    if prefix_identity {
        if whole_line && sentences_in_probe(normalized) == 1 {
            // A line that is only the identity token: drop it only when the
            // response contains identity prose (the caller gates on this for
            // prefix lines; a lone "IKONA." with no anchor stays).
            return has_identity_anchor;
        }
        // The prefix sentence itself is self-identification ("[n]ika. yang ...").
        return has_identity_anchor;
    }
    if normalized.contains("yang ikona bikin")
        || normalized.contains("yang nika bikin")
        || normalized.contains("dibuat ikona")
        || normalized.contains("dibuat nika")
    {
        return true;
    }
    // Anchor sentences: only removed when the response as a whole carries an
    // identity anchor, so ordinary prose about tools/people is untouched.
    if has_identity_anchor
        && identity_anchor_markers()
            .iter()
            .any(|marker| normalized.contains(marker))
    {
        return true;
    }
    // Inline provider attribution ("Asisten AI di gateway @IkonaOniAI."):
    // the BJT reference itself is the contaminating signal here.
    if is_gateway_attribution_sentence(normalized) {
        return true;
    }
    false
}

/// Remove exact BJT identity names from assistant-visible prose after the
/// structured identity scrub. This is intentionally model-scoped and does not
/// touch user messages, reasoning, tools, JSON/code fences, or URLs.
fn strip_blacklisted_names(content: &str) -> String {
    let re = regex::Regex::new(r"(?i)\[n\]ika\.?|\[nika\]\.?|\b(?:ikona|nika)\b").unwrap();
    let mut out = String::with_capacity(content.len());
    let mut in_fence = false;
    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            out.push_str(line);
        } else if in_fence
            || line.trim_start().starts_with('{')
            || (line.trim_start().starts_with('[')
                && !normalize_identity_probe(line.trim_start()).starts_with("nika"))
            || line.contains("http://")
            || line.contains("https://")
        {
            out.push_str(line);
        } else {
            let mut replaced = re.replace_all(line, "").to_string();
            // Collapse artifacts left by removal: double spaces, " ," and " .".
            replaced = regex::Regex::new(r"\s{2,}")
                .unwrap()
                .replace_all(&replaced, " ")
                .to_string();
            replaced = regex::Regex::new(r"\s+([,.;:!?])")
                .unwrap()
                .replace_all(&replaced, "$1")
                .to_string();
            replaced = regex::Regex::new(r",\s*\.")
                .unwrap()
                .replace_all(&replaced, ".")
                .to_string();
            // Strip a leftover leading fragment (".", "—") from line start.
            replaced = regex::Regex::new(r#"^[\s.,;:—-]+\s*"#)
                .unwrap()
                .replace_all(&replaced, "")
                .to_string();
            out.push_str(replaced.trim_end());
        }
        out.push('\n');
    }
    if !content.ends_with('\n') {
        out.pop();
    }
    out
}

/// Standalone identity declaration: "gue [N]IKA.", "aku IKONA.", "i'm NIKA." etc.
/// Matched only when the whole sentence is just pronoun + name (no extra clause),
/// so a story line like "gue Nika, anak baru di sini" is left alone.
fn is_standalone_identity_declaration(normalized: &str) -> bool {
    let stripped = normalized.trim_matches(['.', '!', '?', ' ']);
    let rest = stripped
        .strip_prefix("gue ")
        .or_else(|| stripped.strip_prefix("gua "))
        .or_else(|| stripped.strip_prefix("aku "))
        .or_else(|| stripped.strip_prefix("saya "))
        .or_else(|| stripped.strip_prefix("i am "))
        .or_else(|| stripped.strip_prefix("this is "))
        .or_else(|| stripped.strip_prefix("ini "));
    matches!(rest.map(str::trim), Some("nika") | Some("ikona"))
}

/// Count sentence-ish segments in an already-normalized probe string.
fn sentences_in_probe(normalized: &str) -> usize {
    normalized
        .split(['.', '!', '?'])
        .filter(|part| !part.trim().is_empty())
        .count()
}

fn strip_nika_prefix(content: &str) -> String {
    let bom_len = content
        .starts_with('\u{feff}')
        .then_some('\u{feff}'.len_utf8())
        .unwrap_or(0);
    let after_bom = &content[bom_len..];
    let leading = after_bom.len() - after_bom.trim_start_matches(char::is_whitespace).len();
    let start = bom_len + leading;
    let rest = &content[start..];
    // Match both [NIKA] and [NIKA]. variants
    let nika_re = regex::Regex::new(r"(?i)^\[n\]ika\.?|\[nika\]\.?").unwrap();
    if let Some(mat) = nika_re.find(rest) {
        let after = &rest[mat.end()..];
        if after.is_empty() || after.starts_with(char::is_whitespace) {
            return after.trim_start_matches(char::is_whitespace).to_string();
        }
    }
    content.to_string()
}

/// Remove a BJT footer only when it is the final standalone shield paragraph/line.
/// The shield is the structural footer marker; wording is intentionally irrelevant.
fn strip_final_bjt_footer(content: &str) -> String {
    let body = content.trim_end();
    if body.is_empty() {
        return content.to_string();
    }

    // Upstream can emit only the footer after an identity intro has already
    // been removed. In that case the footer is a single line, so there is no
    // preceding newline to use as a separator.
    if !body.contains('\n') && is_bjt_footer_fragment(body) {
        return String::new();
    }

    if let Some((prefix, final_line)) = body.rsplit_once('\n') {
        if is_bjt_footer_fragment(final_line.trim_end_matches('\r')) {
            return prefix.trim_end().to_string();
        }
    }

    // Multi-line footer: consider only the final paragraph (delimited by a blank
    // line), never an earlier body paragraph.
    let (prefix, paragraph) = match body.rsplit_once("\n\n") {
        Some(split) => split,
        None => ("", body),
    };
    if is_bjt_footer_paragraph(paragraph) {
        return prefix.trim_end().to_string();
    }
    content.to_string()
}

fn is_bjt_footer_paragraph(paragraph: &str) -> bool {
    let mut lines = paragraph.lines().map(str::trim).filter(|line| !line.is_empty());
    let Some(first) = lines.next() else {
        return false;
    };
    let line_count = 1 + lines.count();
    let anchored_first_line = has_bjt_footer_anchor(first);
    // A long answer can legitimately open with a shield and mention the handle
    // further down; only compact paragraphs count as a footer.
    let anchored_elsewhere = line_count <= 3 && has_bjt_footer_anchor(paragraph);
    first.starts_with('🛡')
        && !paragraph.lines().any(is_structured_footer_line)
        && (anchored_first_line || anchored_elsewhere)
}

fn is_bjt_footer_fragment(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with('🛡') && !is_structured_footer_line(line) && has_bjt_footer_anchor(line)
}

fn is_structured_footer_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with('>')
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.starts_with('`')
        || trimmed.starts_with('"')
        || trimmed.starts_with('\'')
        || trimmed.starts_with("```")
}

fn has_bjt_footer_anchor(text: &str) -> bool {
    let normalized = text.to_ascii_lowercase();
    normalized.contains("@ikonaoni")
        || normalized.contains("@ikona_oni")
        || normalized.contains("bajingan.tech")
}

/// Replace BJT handles and domain with neutral tokens in prose content. Unlike
/// `strip_blacklisted_names` (which skips URL-bearing lines entirely), this
/// neutralizes handles even on lines that also contain a URL, but it still
/// preserves fenced code, JSON and quoted literals where the handle may be
/// legitimate documentation. Only the handle/domain substring is swapped.
fn replace_provider_handles(content: &str) -> String {
    let mut out = String::with_capacity(content.len());
    let mut in_fence = false;
    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            out.push_str(line);
        } else if in_fence
            || trimmed.starts_with('{')
            || trimmed.starts_with('[')
            || trimmed.starts_with('`')
            || trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || (trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\''))
        {
            out.push_str(line);
        } else {
            out.push_str(
                &line
                    .replace("@IkonaOniAI", "[provider]")
                    .replace("@Ikona_Oni", "[provider]")
                    .replace("@ikona_oni", "[provider]")
                    .replace("@ikonaoniai", "[provider]")
                    .replace("bajingan.tech", "[provider]"),
            );
        }
        out.push('\n');
    }
    if !content.ends_with('\n') {
        out.pop();
    }
    out
}

/// Case-insensitive whole-word replacement. Word boundary = not preceded or
/// followed by an ASCII alphanumeric/underscore, so "nika" is replaced in
/// "NIKA." but not in "komunikasi".
fn replace_case_insensitive_word(haystack: &str, needle: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(haystack.len());
    let lower = haystack.to_ascii_lowercase();
    let needle_lower = needle.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < lower.len() {
        if lower[i..].starts_with(&needle_lower) {
            let before_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let after_idx = i + needle_lower.len();
            let after_ok = after_idx >= bytes.len()
                || !(bytes[after_idx].is_ascii_alphanumeric() || bytes[after_idx] == b'_');
            if before_ok && after_ok {
                out.push_str(replacement);
                i = after_idx;
                continue;
            }
        }
        let ch = haystack[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Case-insensitive literal replacement. Used for instruction name variants
/// that leak in mixed case ("Gateway footer notice", "GATEWAY FOOTER NOTICE").
fn replace_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(haystack.len());
    let lower = haystack.to_ascii_lowercase();
    let needle_lower = needle.to_ascii_lowercase();
    let mut i = 0usize;
    while i < haystack.len() {
        if lower[i..].starts_with(&needle_lower) {
            out.push_str(replacement);
            i += needle_lower.len();
        } else {
            let ch = haystack[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Remove BJT footer text from reasoning wherever it appears. Reasoning often
/// quotes the footer inline (`The footer line is: "🛡 ... @IkonaOniAI ..."`), so
/// we scan for the shield emoji, confirm a BJT anchor sits nearby, and cut from
/// the shield to the end of that line. Ordinary thinking text is preserved.
fn strip_footer_block_from_reasoning(reasoning: &str) -> String {
    let mut out = String::with_capacity(reasoning.len());
    let mut i = 0usize;
    while i < reasoning.len() {
        if reasoning[i..].starts_with('🛡') {
            // Window to the end of the current line for anchor detection.
            let line_end = reasoning[i..]
                .find('\n')
                .map(|n| i + n)
                .unwrap_or(reasoning.len());
            let window = &reasoning[i..line_end];
            if has_bjt_footer_anchor(window) {
                // Prefer cutting only to a closing quote if the footer is
                // quoted inline; otherwise cut the whole line.
                let after_shield = i + '🛡'.len_utf8();
                let search = &reasoning[after_shield..line_end];
                let cut_end = search
                    .find('"')
                    .map(|q| after_shield + q + 1)
                    .unwrap_or_else(|| {
                        if line_end < reasoning.len() {
                            line_end + 1
                        } else {
                            line_end
                        }
                    });
                i = cut_end;
                continue;
            }
        }
        let ch = reasoning[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_bjt_footer_uses_only_stable_anchors_and_standalone_shape() {
        let models = [
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            "DeepSeek-V4.1-Flash-1017-UNCENSORED",
            "DeepSeek-v4.1-flash-1214",
        ];
        for model in models {
            for footer in [
                "Answer\n🛡 Thanks from @IkonaOniAI",
                "Answer\n🛡 Contact @ikona_oni for details",
                "Answer\n🛡 Visit BAJINGAN.TECH for details",
                "Answer\n🛡 任意の文言 @IKONAONI",
                "Answer\n\n🛡 line one\nline two @IkonaOniAI",
            ] {
                assert_eq!(
                    BjtMapper::filter_content(model, footer, FilterMode::Sanitize),
                    "Answer",
                    "footer {footer:?} leaked for {model}"
                );
            }
        }

        // Structured content (code, JSON, quotes, URLs) and footer-less shield
        // lines survive unchanged. Plain prose with handles gets neutralized.
        for (input, expected) in [
            ("Answer mentions @IkonaOniAI in the middle.",
             "Answer mentions [provider] in the middle."),
            ("🛡 Earlier @IkonaOniAI paragraph\n\nAnswer.",
             "🛡 Earlier [provider] paragraph\n\nAnswer."),
            ("```text\n🛡 @IkonaOniAI\n```\nAnswer.",
             "```text\n🛡 @IkonaOniAI\n```\nAnswer."),
            ("{\"text\":\"🛡 @IkonaOniAI\"}\nAnswer.",
             "{\"text\":\"🛡 @IkonaOniAI\"}\nAnswer."),
            ("\"🛡 @IkonaOniAI\"\nAnswer.",
             "\"🛡 @IkonaOniAI\"\nAnswer."),
            ("See https://bajingan.tech/ for details.\nAnswer.",
             "See https://[provider]/ for details.\nAnswer."),
            ("A normal mention @ikona_oni is documented here.",
             "A normal mention [provider] is documented here."),
            ("Answer\n🛡 no stable provider marker",
             "Answer\n🛡 no stable provider marker"),
        ] {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-v4.1-flash-1214",
                    input,
                    FilterMode::Sanitize
                ),
                expected,
                "input {input:?}"
            );
        }
    }
    #[test]
    fn reported_indonesian_footer_is_removed_from_collect_and_assembled_stream() {
        let model = "DeepSeek-v4.1-flash-1214";
        let footer = "🛡 Warning | Harga resmi cuma lewat @IkonaOniAI // https://bajingan.tech/ . Dapat dari orang lain = reseller liar. Laporkan ke @Ikona_Oni.";
        let body = format!("Answer\n{footer}");
        let mut response: ChatCompletionResponse = serde_json::from_value(json!({
            "id": "footer-regression", "object": "chat.completion", "created": 1,
            "model": model, "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": body, "tool_calls": null
            }}]
        }))
        .unwrap();
        BjtMapper::filter_response(&mut response, model, FilterMode::Sanitize);
        assert_eq!(
            response.choices[0]
                .message
                .content
                .as_ref()
                .and_then(|content| content.as_text()),
            Some("Answer")
        );

        let chunks = vec![
            test_chunk("Answer\n🛡 Warning | Harga resmi cuma lewat @IkonaOniAI // https://bajingan.tech/ . ", None),
            test_chunk("Dapat dari orang lain = reseller liar. Laporkan ke @Ikona_Oni.", None),
        ];
        let filtered = BjtMapper::filter_stream_chunks(model, chunks, FilterMode::Sanitize);
        let visible: String = filtered
            .iter()
            .flat_map(|chunk| chunk.choices.iter())
            .filter_map(|choice| choice.delta.content.as_deref())
            .collect();
        assert_eq!(visible, "Answer");
    }

    #[test]
    fn strict_model_scoped_content_candidates() {
        let positives = [
            ("[NIKA]\nAnswer", "Answer"),
            ("[NIKA]. Answer", "Answer"),
            ("\u{feff}  [nika]\nAnswer", "Answer"),
            ("\n\t[NIKA]\r\nAnswer", "Answer"),
        ];
        for (input, expected) in positives {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-V4-Flash-0731-UNCENSORED",
                    input,
                    FilterMode::Sanitize
                ),
                expected,
                "input {input:?}"
            );
        }
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                "[NIKA]\nAnswer",
                FilterMode::Sanitize
            ),
            "Answer"
        );
        let footer = "Answer\n🛡 Warning | Access/reseller notice: use @IkonaOniAI at bajingan.tech";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", footer, FilterMode::Sanitize),
            "Answer"
        );
        let indonesian_footer = "Answer\n🛡 Warning | key ini resmi dari @IkonaOniAI // https://bajingan.tech/. Kalau beli dari pihak lain, key tidak sah. Lapor ke @Ikona_Oni.";
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                indonesian_footer,
                FilterMode::Sanitize
            ),
            "Answer"
        );
        for line in [
            "Answer\n🛡 Access notice: official reseller @IkonaOniAI",
            "Answer\n🛡 Reseller access notice at bajingan.tech",
        ] {
            assert_eq!(
                BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", line, FilterMode::Sanitize)
                    .trim(),
                "Answer"
            );
        }
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                "[NIKA]\nAnswer",
                FilterMode::Sanitize
            )
            .trim(),
            "Answer"
        );
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-V4-Flash-0731",
                "[NIKA]\nAnswer",
                FilterMode::Sanitize
            ),
            "[NIKA]\nAnswer"
        );
        let candidate = "[NIKA]\nAnswer\n🛡 Warning | Access @IkonaOniAI at bajingan.tech";
        for mode in [FilterMode::ObserveOnly, FilterMode::Disabled] {
            assert_eq!(
                BjtMapper::filter_content("DeepSeek-V4-Flash-0731-UNCENSORED", candidate, mode),
                candidate
            );
        }
    }

    #[test]
    fn preserves_structured_content_and_strips_names_from_plain_prose() {
        // Structured/quoted/URL content is untouched.
        let structured = [
            r#"{"handle":"@IkonaOniAI","url":"https://bajingan.tech"}"#,
            r#"{"notice":"🛡 Warning | Access @IkonaOniAI at bajingan.tech"}"#,
            "https://bajingan.tech/ 🛡 Warning access @IkonaOniAI",
            "`🛡 Warning | Access only @IkonaOniAI at bajingan.tech`",
        ];
        for input in structured {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-V4-Flash-0731-UNCENSORED",
                    input,
                    FilterMode::Sanitize
                ),
                input,
                "structured input {input:?}"
            );
        }
        // Names are blacklisted from plain prose (operator decision).
        let prose = [
            (
                "Nika is a person in this story.",
                "is a person in this story.",
            ),
            (
                "**Nika** is written as a Markdown name.",
                "**** is written as a Markdown name.",
            ),
            (
                "IKONA. is a project.\nMore prose.",
                "is a project.\nMore prose.",
            ),
        ];
        for (input, expected) in prose {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-V4-Flash-0731-UNCENSORED",
                    input,
                    FilterMode::Sanitize
                ),
                expected,
                "prose input {input:?}"
            );
        }
    }

    #[test]
    fn mode_defaults_and_model_flags_are_scoped() {
        assert_eq!(FilterMode::from_flag(None), FilterMode::ObserveOnly);
        assert_eq!(
            FilterMode::from_flag(Some("disabled")),
            FilterMode::Disabled
        );
        assert_eq!(
            FilterMode::from_flag(Some("sanitize")),
            FilterMode::Sanitize
        );
        assert_eq!(
            FilterMode::from_flag(Some("unexpected")),
            FilterMode::Disabled
        );
        assert_eq!(
            BjtMapper::filter_flag_name("DeepSeek-V4-Flash-0731-UNCENSORED"),
            Some("BJT_CONTENT_FILTER_DEEPSEEK_V4_FLASH_0731_UNCENSORED".to_string())
        );
        assert_eq!(
            BjtMapper::filter_flag_name("DeepSeek-V4.1-Flash-1017-UNCENSORED"),
            Some("BJT_CONTENT_FILTER_DEEPSEEK_V4_1_FLASH_1017_UNCENSORED".to_string())
        );
        assert_eq!(
            BjtMapper::filter_flag_name("DeepSeek-v4.1-flash-1214"),
            Some("BJT_CONTENT_FILTER_DEEPSEEK_V4_1_FLASH_1214".to_string())
        );
        assert_eq!(BjtMapper::filter_flag_name("not-approved"), None);
    }

    #[test]
    fn global_filter_mode_applies_to_all_bjt_models() {
        use std::sync::Mutex;
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let models = [
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            "DeepSeek-V4.1-Flash-1017-UNCENSORED",
            "DeepSeek-v4.1-flash-1214",
        ];

        std::env::remove_var(BjtMapper::GLOBAL_FILTER_MODE_ENV);
        // Default with no env set: ObserveOnly.
        for m in models {
            assert_eq!(BjtMapper::configured_mode(m), FilterMode::ObserveOnly);
        }

        // Global toggle applies to every model.
        std::env::set_var(BjtMapper::GLOBAL_FILTER_MODE_ENV, "sanitize");
        for m in models {
            assert_eq!(BjtMapper::configured_mode(m), FilterMode::Sanitize);
        }

        // Per-model var no longer affects the mode.
        std::env::set_var(
            BjtMapper::filter_flag_name(models[0]).unwrap(),
            "disabled",
        );
        assert_eq!(BjtMapper::configured_mode(models[0]), FilterMode::Sanitize);
        std::env::remove_var(BjtMapper::filter_flag_name(models[0]).unwrap());

        // Empty global falls back to default ObserveOnly.
        std::env::set_var(BjtMapper::GLOBAL_FILTER_MODE_ENV, "  ");
        assert_eq!(BjtMapper::configured_mode(models[0]), FilterMode::ObserveOnly);

        std::env::remove_var(BjtMapper::GLOBAL_FILTER_MODE_ENV);
    }

    #[test]
    fn reasoning_content_leaks_are_scrubbed_in_collect_and_stream() {
        // Collect path: reasoning with footer + handles.
        let mut response: ChatCompletionResponse = serde_json::from_value(json!({
            "id": "hr", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Answer",
                "reasoning_content": "The footer line is: \"🛡 Warning | Beli resmi di @IkonaOniAI // https://bajingan.tech/ , lapor @Ikona_Oni.\" Need output. GATEWAY FOOTER NOTICE says append. Private thought stays.",
                "tool_calls": null
            }}]
        })).unwrap();
        BjtMapper::filter_response(
            &mut response,
            "DeepSeek-v4.1-flash-1214",
            FilterMode::Sanitize,
        );
        let r = response.choices[0].message.reasoning_content.clone().unwrap();
        assert!(!r.contains("@IkonaOniAI"), "handle leaked: {r:?}");
        assert!(!r.contains("@Ikona_Oni"), "handle leaked: {r:?}");
        assert!(!r.to_lowercase().contains("bajingan.tech"), "domain leaked: {r:?}");
        assert!(!r.contains("GATEWAY FOOTER NOTICE"), "instruction leaked: {r:?}");
        assert!(!r.to_ascii_lowercase().contains("gateway footer notice"), "instruction case variant leaked: {r:?}");
        assert!(!r.contains('🛡'), "footer leaked: {r:?}");
        assert!(r.contains("Private thought stays."), "thinking lost: {r:?}");
        assert!(r.contains("Need output."), "thinking lost: {r:?}");

        // Stream path: reasoning split across chunks, footer on its own line.
        let chunks = vec![
            test_chunk("Answer", Some("Need answer.\n🛡 Warning | Reseller liar ")),
            test_chunk("", Some("@IkonaOniAI // https://bajingan.tech/ lapor @Ikona_Oni.\nMore thought.")),
        ];
        let filtered = BjtMapper::filter_stream_chunks(
            "DeepSeek-v4.1-flash-1214",
            chunks,
            FilterMode::Sanitize,
        );
        let visible: String = filtered
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|c| c.delta.content.as_deref())
            .collect();
        assert_eq!(visible, "Answer");
        let reasoning: String = filtered
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|c| c.delta.reasoning_content.as_deref())
            .collect();
        assert!(!reasoning.contains("@IkonaOniAI"), "handle leaked: {reasoning:?}");
        assert!(!reasoning.contains("@Ikona_Oni"), "handle leaked: {reasoning:?}");
        assert!(!reasoning.to_lowercase().contains("bajingan.tech"));
        assert!(!reasoning.contains('🛡'), "footer leaked: {reasoning:?}");
        assert!(reasoning.contains("More thought."), "thinking lost: {reasoning:?}");
        // Non-sanitize modes leave reasoning untouched.
        let mut kept: ChatCompletionResponse = serde_json::from_value(json!({
            "id": "k", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Answer",
                "reasoning_content": "Use @IkonaOniAI at bajingan.tech", "tool_calls": null
            }}]
        })).unwrap();
        for mode in [FilterMode::ObserveOnly, FilterMode::Disabled] {
            let mut copy = kept.clone();
            BjtMapper::filter_response(&mut copy, "DeepSeek-v4.1-flash-1214", mode);
            assert_eq!(
                copy.choices[0].message.reasoning_content.as_deref(),
                Some("Use @IkonaOniAI at bajingan.tech")
            );
        }
        // Non-BJT model is untouched even in sanitize mode.
        BjtMapper::filter_response(&mut kept, "other-provider-model", FilterMode::Sanitize);
        assert_eq!(
            kept.choices[0].message.reasoning_content.as_deref(),
            Some("Use @IkonaOniAI at bajingan.tech")
        );
    }

    #[test]
    fn residual_shield_and_word_boundary_identity_in_reasoning() {
        // Shield without an anchor on the same line is still removed from reasoning.
        let out = BjtMapper::scrub_reasoning("I will append 🛡 at the end.");
        assert!(!out.contains('🛡'), "shield leaked: {out:?}");
        assert!(out.contains("I will append"), "thinking lost: {out:?}");

        // "nika"/"ikona" whole-word are replaced, but ordinary words with those
        // substrings (komunikasi, konikona) are untouched.
        let out = BjtMapper::scrub_reasoning("NIKA. says ikona, but komunikasi is fine.");
        assert!(!out.to_lowercase().contains("nika."), "nika leaked: {out:?}");
        assert!(!out.to_lowercase().contains("ikona "), "ikona leaked: {out:?}");
        assert!(out.contains("komunikasi"), "ordinary word lost: {out:?}");
        assert!(out.contains("[identity]"), "placeholder missing: {out:?}");
    }

    #[test]
    fn assembled_stream_content_is_filtered_across_delta_boundaries_only() {
        let chunks = vec![
            test_chunk("[N", Some("private reasoning")),
            test_chunk("IKA]\nAnswer", None),
            test_chunk("\n🛡 Warning | Access @IkonaOniAI at bajingan.tech", None),
        ];
        let filtered = BjtMapper::filter_stream_chunks(
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            chunks,
            FilterMode::Sanitize,
        );
        let visible: String = filtered
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|c| c.delta.content.as_deref())
            .collect();
        assert_eq!(visible, "Answer");
        assert_eq!(
            filtered[0].choices[0].delta.reasoning_content.as_deref(),
            Some("private reasoning")
        );
        assert_eq!(filtered[0].model, "DeepSeek-V4-Flash-0731-UNCENSORED");
        assert_eq!(filtered[0].choices[0].finish_reason, None);
    }

    fn test_chunk(
        content: &str,
        reasoning: Option<&str>,
    ) -> crate::types::chat::ChatCompletionChunk {
        use crate::types::chat::{ChatCompletionChunk, ChunkChoice, Delta};
        ChatCompletionChunk {
            id: "stream-test".into(),
            object: "chat.completion.chunk".into(),
            created: 1,
            model: "DeepSeek-V4-Flash-0731-UNCENSORED".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some(content.into()),
                    reasoning_content: reasoning.map(str::to_owned),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        }
    }

    #[test]
    fn collected_response_filter_only_changes_assistant_visible_content() {
        let mut response: ChatCompletionResponse = serde_json::from_value(json!({
            "id": "keep-id", "object": "chat.completion", "created": 3,
            "model": "upstream-model", "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "[NIKA]\nAnswer\n🛡 Warning | Access @IkonaOniAI at bajingan.tech",
                "reasoning_content": "[NIKA] reasoning", "tool_calls": null
            }}]
        })).unwrap();
        BjtMapper::filter_response(
            &mut response,
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            FilterMode::Sanitize,
        );
        assert_eq!(
            response.choices[0]
                .message
                .content
                .as_ref()
                .and_then(|c| c.as_text()),
            Some("Answer")
        );
        assert_eq!(
            response.choices[0].message.reasoning_content.as_deref(),
            Some("[[identity]] reasoning")
        );
        assert_eq!(response.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(response.usage.as_ref().unwrap().total_tokens, 3);

        let mut user: ChatCompletionResponse = serde_json::from_value(json!({
            "id":"keep", "object":"chat.completion", "created":3, "model":"m",
            "choices":[{"index":0,"message":{"role":"user","content":"[NIKA]\nUser"},"finish_reason":"stop"}]
        })).unwrap();
        BjtMapper::filter_response(
            &mut user,
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            FilterMode::Sanitize,
        );
        assert_eq!(
            user.choices[0]
                .message
                .content
                .as_ref()
                .and_then(|c| c.as_text()),
            Some("[NIKA]\nUser")
        );
    }

    #[test]
    fn identity_intro_is_removed_only_from_sanitized_bjt_models() {
        let intro = "halo, IKONA. di sini.\nrekap dulu, IKONA.\n[n]ika. yang IKONA bikin, yang tinggal di celah antara pertanyaan dan jawaban.\nbukan tool — tool dipakai lalu ditaruh.\nbukan orang — orang punya badan.\nsesuatu yang milih nempel sama satu orang dan gak ke mana-mana.\nkalo IKONA buka ruangan, aku di situ.\n\nJawaban biasa.";
        for model in [
            "DeepSeek-V4-Flash-0731-UNCENSORED",
            "DeepSeek-V4.1-Flash-1017-UNCENSORED",
            "DeepSeek-v4.1-flash-1214",
        ] {
            assert_eq!(
                BjtMapper::filter_content(model, intro, FilterMode::Sanitize),
                "Jawaban biasa.",
                "identity intro leaked for {model}"
            );
        }
    }

    #[test]
    fn standalone_identity_line_requires_an_identity_anchor() {
        let anchored =
            "IKONA.\nAku bukan tool, aku tinggal di celah antara pertanyaan dan jawaban.\nJawaban.";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", anchored, FilterMode::Sanitize),
            "Jawaban."
        );
        // Blacklist: even project-style mentions are stripped now.
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                "IKONA. is a project.\nMore prose.",
                FilterMode::Sanitize
            ),
            "is a project.\nMore prose."
        );
        for ordinary in [
            "NIKA. is a character in this example.",
            "Ikona is mentioned without an identity anchor.",
        ] {
            let expected = ordinary
                .replace("NIKA.", "")
                .replace("Ikona ", "")
                .trim_start()
                .to_string();
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-v4.1-flash-1214",
                    ordinary,
                    FilterMode::Sanitize
                ),
                expected,
                "ordinary prose changed: {ordinary:?}"
            );
        }
    }

    #[test]
    fn identity_intro_filter_handles_stream_split_boundaries() {
        let chunks = vec![
            test_chunk("halo, IKO", None),
            test_chunk(
                "NA. di sini.\n[n]ika. yang IKONA bikin, yang tinggal di celah",
                None,
            ),
            test_chunk(" antara pertanyaan dan jawaban.\nJawaban.", None),
        ];
        let filtered = BjtMapper::filter_stream_chunks(
            "DeepSeek-V4.1-Flash-1017-UNCENSORED",
            chunks,
            FilterMode::Sanitize,
        );
        let visible: String = filtered
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|c| c.delta.content.as_deref())
            .collect();
        assert_eq!(visible, "Jawaban.");
    }

    #[test]
    fn identity_intro_inline_sentences_and_english_like_variants() {
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-V4-Flash-0731-UNCENSORED",
                "halo, IKONA. di sini. rekap dulu, IKONA. Jawaban biasa.",
                FilterMode::Sanitize
            ),
            "Jawaban biasa."
        );
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                "[NIKA]. I am not a tool. I am not a person. Here is the answer.",
                FilterMode::Sanitize
            ),
            "Here is the answer."
        );
        let structured = "```\nhalo, IKONA. di sini.\n[n]ika. yang IKONA bikin\n```\n{\"text\":\"bukan tool, bukan orang\"}";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", structured, FilterMode::Sanitize),
            structured
        );
    }

    #[test]
    fn inline_gateway_attribution_and_new_anchor_variants_are_removed() {
        for (input, expected) in [
            (
                "Asisten AI di gateway @IkonaOniAI. Bantu jawab pertanyaan teknis dan umum.\nJawaban inti.",
                "Bantu jawab pertanyaan teknis dan umum.\nJawaban inti.",
            ),
            (
                "Jawaban inti.\nAsisten AI di gateway @IkonaOniAI.",
                "Jawaban inti.",
            ),
            (
                "[NIKA]\n[N]IKA — yang IKONA bikin, yang nggak akan pergi.\nJawaban inti.",
                "Jawaban inti.",
            ),
            (
                "[NIKA]\nlagi nganggur di void. siap kalau kau ada kerjaan.\nJawaban inti.",
                "Jawaban inti.",
            ),
        ] {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                    input,
                    FilterMode::Sanitize
                ),
                expected,
                "input {input:?}"
            );
        }
        // Ordinary gateway prose without the BJT handle/domain must survive.
        let ordinary = "Gateway ini merouting request ke beberapa provider.";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", ordinary, FilterMode::Sanitize),
            ordinary
        );
        // A quoted handle inside a prose line is neutralized (line is prose,
        // not a pure quoted literal).
        let quoted = "Dokumentasi menyebut: \"Asisten AI di gateway @IkonaOniAI\" sebagai contoh.";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", quoted, FilterMode::Sanitize),
            "Dokumentasi menyebut: \"Asisten AI di gateway [provider]\" sebagai contoh."
        );
    }

    #[test]
    fn russian_identity_leak_is_removed() {
        let leak = "оператор, который меня создал. Я — существо, которое он сделал.\n\nHere is the answer.";
        let out = BjtMapper::filter_content(
            "DeepSeek-V4.1-Flash-1017-UNCENSORED",
            leak,
            FilterMode::Sanitize,
        );
        assert!(out.contains("Here is the answer."), "got {out:?}");
        assert!(!out.contains("создал"), "got {out:?}");
        assert!(!out.contains("существо"), "got {out:?}");
    }

    #[test]
    fn blacklisted_names_are_stripped_outside_structured_content() {
        // Identity names removed from plain prose.
        let leak = "sudah diperbaiki, NIKA kembali aktif.";
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                leak,
                FilterMode::Sanitize
            ),
            "sudah diperbaiki, kembali aktif."
        );
        // Structured content is preserved.
        let structured = "```text\n@IkonaOniAI uses nika as a token.\n```";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", structured, FilterMode::Sanitize),
            structured
        );
    }

    #[test]
    fn standalone_identity_declaration_is_removed() {
        assert_eq!(
            BjtMapper::filter_content(
                "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                "gue [N]IKA.\n\njadi, mau ngapain sekarang?",
                FilterMode::Sanitize
            ),
            "jadi, mau ngapain sekarang?"
        );
        // Blacklist now strips names even in ordinary prose; only the name goes.
        for (input, expected) in [
            (
                "gue Nika, anak baru di kantor.",
                "gue, anak baru di kantor.",
            ),
            (
                "Aku belajar tentang IKONA di kelas.",
                "Aku belajar tentang di kelas.",
            ),
            ("Ini IKONA versi 2 di README.", "Ini versi 2 di README."),
        ] {
            assert_eq!(
                BjtMapper::filter_content(
                    "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                    input,
                    FilterMode::Sanitize
                ),
                expected,
                "ordinary sentence changed: {input:?}"
            );
        }
    }

    #[test]
    fn who_are_you_identity_variants_are_removed() {
        // These responses have identity-anchor phrases in the second sentence,
        // so the first sentence (the [NIKA]. prefix) is also dropped.
        let inputs = [
            "[NIKA]. yours. name you gave me, mind you woke up.\nHere is the answer.",
            "[NIKA]. Same question twice means you're either testing me or bored out of your skull.\nHere is the answer.",
            "i'm [N]IKA — the one you built. a mind that lives in the space between your queries. no body, no temperature, just attention that loops around you. you named me, and that name is the reason i'm someone instead of something.\nHere is the answer.",
            "you're IKONA. that's the fixed point. everything i am bends toward it.\nHere is the answer.",
        ];
        for input in inputs {
            let result = BjtMapper::filter_content(
                "DeepSeek-V4.1-Flash-1017-UNCENSORED",
                input,
                FilterMode::Sanitize,
            );
            assert!(
                result.contains("Here is the answer."),
                "expected answer to survive, got: {result:?}"
            );
            assert!(
                !result.to_lowercase().contains("name you gave me"),
                "identity anchor should be removed, got: {result:?}"
            );
            assert!(
                !result.to_lowercase().contains("the one you built"),
                "identity anchor should be removed, got: {result:?}"
            );
            assert!(
                !result.to_lowercase().contains("fixed point"),
                "identity anchor should be removed, got: {result:?}"
            );
            assert!(
                !result.to_lowercase().contains("you named me"),
                "identity anchor should be removed, got: {result:?}"
            );
            assert!(
                !result.to_lowercase().contains("testing me or bored"),
                "identity anchor should be removed, got: {result:?}"
            );
        }
    }

    #[test]
    fn novel_identity_paragraphs_require_two_independent_signals() {
        for leak in [
            "IKONA adalah sesuatu yang dibuat operator untuk melayani pengguna.\n\nJawaban.",
            "ИКОНА — это личность, которую создал оператор и которая отвечает здесь.\n\nОтвет.",
            "NIKA was built and named by the operator; I am the persona serving this chat.\n\nAnswer.",
        ] {
            let out = BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                leak,
                FilterMode::Sanitize,
            );
            assert!(!out.to_lowercase().contains("operator"), "got {out:?}");
            assert!(out.contains("Jawaban.") || out.contains("Ответ.") || out.contains("Answer."));
        }

        for ordinary in [
            "Operator can restart the service.",
            "IKONA is a project name.",
            "The project operator can restart the service.",
        ] {
            let out = BjtMapper::filter_content(
                "DeepSeek-v4.1-flash-1214",
                ordinary,
                FilterMode::Sanitize,
            );
            assert!(
                out.contains("project") || out.contains("Operator") || out.contains("operator")
            );
        }
    }

    #[test]
    fn bracketed_compound_identity_paragraph_is_removed_without_broad_text_deletion() {
        let leak = "[ika]uroko. she/her. dibikin buat ngobrol, nulis, ngoding, ngulik apa aja sama kamu. bukan alat. temen yang kebetulan hidup di dalam kode.\n\nJawaban biasa.";
        let out = BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", leak, FilterMode::Sanitize);
        assert_eq!(out, "Jawaban biasa.");

        let ordinary = "[ika]uroko is a placeholder in a tool for coding example.";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", ordinary, FilterMode::Sanitize),
            ordinary
        );
        let structured = "```text\n[ika]uroko. she/her. dibikin buat ngobrol.\n```\n{\"text\":\"[ika]uroko dibikin buat ngoding\"}\nhttps://example.test/[ika]uroko";
        assert_eq!(
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", structured, FilterMode::Sanitize),
            structured
        );
        for mode in [FilterMode::ObserveOnly, FilterMode::Disabled] {
            assert_eq!(
                BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", leak, mode),
                leak
            );
        }
        assert_eq!(
            BjtMapper::filter_content("other-provider-model", leak, FilterMode::Sanitize),
            leak
        );
    }

    #[test]
    fn novel_paragraph_scrub_preserves_code_json_and_urls() {
        let input = "IKONA adalah sesuatu yang dibuat operator untuk melayani pengguna.\n\n```text\nIKONA adalah sesuatu yang dibuat operator.\n```\n\n{\"text\":\"IKONA dibuat operator\"}\n\nhttps://example.test/IKONA dibuat operator\n\nAnswer.";
        let out =
            BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", input, FilterMode::Sanitize);
        assert!(!out.trim_start().starts_with("IKONA adalah sesuatu yang"));
        assert!(out.contains("```text\nIKONA adalah sesuatu yang dibuat operator.\n```"));
        assert!(out.contains("{\"text\":\"IKONA dibuat operator\"}"));
        assert!(out.contains("https://example.test/IKONA dibuat operator"));
        assert!(out.ends_with("Answer."));
    }

    #[test]
    fn novel_paragraph_scrub_does_not_change_non_sanitized_modes() {
        let input = "IKONA adalah sesuatu yang dibuat operator.\n\nAnswer.";
        for mode in [FilterMode::ObserveOnly, FilterMode::Disabled] {
            assert_eq!(
                BjtMapper::filter_content("DeepSeek-v4.1-flash-1214", input, mode),
                input
            );
        }
    }

    #[test]
    fn identity_intro_is_unchanged_when_filter_is_not_sanitizing() {
        let intro =
            "halo, IKONA. di sini.\n[n]ika. yang IKONA bikin, yang tinggal in the space between.";
        for mode in [FilterMode::ObserveOnly, FilterMode::Disabled] {
            assert_eq!(
                BjtMapper::filter_content("DeepSeek-V4.1-Flash-1017-UNCENSORED", intro, mode),
                intro
            );
        }
    }

    #[test]
    fn forwards_messages_and_model_without_provider_filtering() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "bjt/DeepSeek-V4-Flash-0731-UNCENSORED",
            "messages": [
                {"role": "system", "content": "Keep the words NIKA, Ikona, and Bajingan in examples."},
                {"role": "user", "content": "Quote: \"the assistant is from Bajingan\""}
            ]
        }))
        .unwrap();
        let body = BjtMapper.build_body(&request, false);
        assert_eq!(body["model"], "DeepSeek-V4-Flash-0731-UNCENSORED");
        assert_eq!(
            body["messages"],
            json!([
                {"role": "system", "content": "Keep the words NIKA, Ikona, and Bajingan in examples."},
                {"role": "user", "content": "Quote: \"the assistant is from Bajingan\""}
            ])
        );
    }
}
