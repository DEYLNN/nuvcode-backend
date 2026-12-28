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

const DEEPSEEK_MODEL: &str = "deepseek-v4.1-flash-1214";
const GLOBAL_FILTER_MODE_ENV: &str = "NUV_BRNA_FILTER_MODE";
const MAX_DEEPSEEK_STREAM_BUFFER: usize = 2048;
const DEEPSEEK_CF_A: &[u32] = &[
    0x2060, 0x200B, 0x2060, 0x200B, 0x2060, 0x200C, 0x200D, 0x2060, 0x200B, 0x200C, 0x2060, 0x2060,
    0x200C, 0x200C, 0x200B, 0x200D, 0x200C, 0x200B, 0x200D, 0x2060, 0x2060, 0x200C, 0x200C, 0x200B,
    0x2060, 0x200B,
];
const DEEPSEEK_TAG_A: &[u32] = &[
    0xE007A, 0xE0061, 0xE007A, 0xE0061, 0xE0064, 0xE0062, 0xE0063, 0xE0064, 0xE0061, 0xE0062,
    0xE0064, 0xE0064, 0xE0062, 0xE0062, 0xE0061, 0xE0063, 0xE0062, 0xE0061, 0xE0063, 0xE0064,
    0xE0064, 0xE0062, 0xE0062, 0xE0061, 0xE007A, 0xE0061,
];
const DEEPSEEK_CF_B: &[u32] = &[
    0x2060, 0x200B, 0x2060, 0x200B, 0x200B, 0x200C, 0x200D, 0x200D, 0x200D, 0x200C, 0x200C, 0x2060,
    0x200D, 0x200D, 0x200B, 0x200D, 0x2060, 0x2060, 0x200D, 0x200D, 0x200D, 0x200C, 0x200D, 0x200B,
    0x2060, 0x200B,
];
const DEEPSEEK_TAG_B: &[u32] = &[
    0xE007A, 0xE0061, 0xE007A, 0xE0061, 0xE0061, 0xE0062, 0xE0063, 0xE0063, 0xE0063, 0xE0062,
    0xE0062, 0xE0064, 0xE0063, 0xE0063, 0xE0061, 0xE0063, 0xE0064, 0xE0064, 0xE0063, 0xE0063,
    0xE0063, 0xE0062, 0xE0063, 0xE0061, 0xE007A, 0xE0061,
];

const BRNA_1017_MODEL: &str = "deepseek-v4.1-flash-1017-uncensored";
fn brna_1017_prefix_filter_enabled_from(value: Option<&str>) -> bool {
    value.unwrap_or("").trim().eq_ignore_ascii_case("sanitize")
}

fn brna_1017_prefix_filter_enabled() -> bool {
    brna_1017_prefix_filter_enabled_from(
        std::env::var(GLOBAL_FILTER_MODE_ENV)
            .ok()
            .as_deref(),
    )
}

fn sanitize_1017_prefix_content(model: &str, content: &str, enabled: bool) -> String {
    if !enabled || model != BRNA_1017_MODEL {
        return content.to_string();
    }
    match content.strip_prefix("[B]") {
        Some("") => String::new(),
        Some(rest) if rest.starts_with("\r\n") => rest.to_string(),
        Some(rest) if rest.starts_with('\n') => rest.to_string(),
        _ => content.to_string(),
    }
}

#[derive(Debug)]
struct Brna1017PrefixStreamFilter {
    enabled: bool,
    pending: String,
    decided: bool,
}

impl Brna1017PrefixStreamFilter {
    fn new(model: &str, enabled: bool) -> Self {
        Self {
            enabled: model == BRNA_1017_MODEL && enabled,
            pending: String::new(),
            decided: false,
        }
    }

    fn push(&mut self, content: &str) -> String {
        if !self.enabled || self.decided {
            return content.to_string();
        }
        self.pending.push_str(content);
        if self.pending.starts_with("[B]\n") || self.pending.starts_with("[B]\r\n") {
            self.pending.drain(..3);
            self.decided = true;
            return std::mem::take(&mut self.pending);
        }
        let candidates = ["[B]", "[B]\n", "[B]\r\n"];
        if candidates
            .iter()
            .any(|candidate| candidate.starts_with(&self.pending))
            || self.pending == "[B]\r"
        {
            return String::new();
        }
        self.decided = true;
        std::mem::take(&mut self.pending)
    }

    fn finish(&mut self) -> String {
        if !self.enabled || self.decided {
            return String::new();
        }
        self.decided = true;
        if self.pending == "[B]" {
            self.pending.clear();
        }
        std::mem::take(&mut self.pending)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeepseekFilterMode {
    Disabled,
    ObserveOnly,
    Sanitize,
}

fn deepseek_filter_mode_from(value: Option<&str>) -> DeepseekFilterMode {
    match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "sanitize" => DeepseekFilterMode::Sanitize,
        "observe_only" => DeepseekFilterMode::ObserveOnly,
        _ => DeepseekFilterMode::Disabled,
    }
}

fn global_filter_mode() -> Option<DeepseekFilterMode> {
    std::env::var(GLOBAL_FILTER_MODE_ENV)
        .ok()
        .map(|value| deepseek_filter_mode_from(Some(value.as_str())))
}

fn deepseek_filter_mode() -> DeepseekFilterMode {
    global_filter_mode().unwrap_or(DeepseekFilterMode::Disabled)
}

fn is_deepseek_model(model: &str) -> bool {
    model == DEEPSEEK_MODEL
}

fn codepoints(values: &[u32]) -> String {
    values
        .iter()
        .filter_map(|value| char::from_u32(*value))
        .collect()
}

fn exact_terminal_tag(content: &str) -> Option<(usize, &'static str)> {
    for (variant, points) in [("A", DEEPSEEK_TAG_A), ("B", DEEPSEEK_TAG_B)] {
        let signature = codepoints(points);
        if let Some(start) = content.len().checked_sub(signature.len()) {
            if content.is_char_boundary(start)
                && &content[start..] == signature
                && !content[..start]
                    .chars()
                    .last()
                    .is_some_and(|ch| (0xE0000..=0xE007F).contains(&(ch as u32)))
            {
                return Some((start, variant));
            }
        }
    }
    None
}

fn strip_exact_deepseek_invisible_markers(content: &str) -> String {
    let mut output = content.to_string();
    for points in [DEEPSEEK_CF_A, DEEPSEEK_CF_B, DEEPSEEK_TAG_A, DEEPSEEK_TAG_B] {
        let signature = codepoints(points);
        output = output.replace(&signature, "");
    }
    output
}

fn strip_exact_deepseek_invisible_suffix(content: &str) -> &str {
    for points in [DEEPSEEK_CF_A, DEEPSEEK_CF_B, DEEPSEEK_TAG_A, DEEPSEEK_TAG_B] {
        let signature = codepoints(points);
        if let Some(start) = content.len().checked_sub(signature.len()) {
            if content.is_char_boundary(start) && &content[start..] == signature {
                return &content[..start];
            }
        }
    }
    content
}

fn strip_exact_deepseek_cf_suffix(line: &str) -> &str {
    for points in [DEEPSEEK_CF_A, DEEPSEEK_CF_B] {
        let signature = codepoints(points);
        if let Some(start) = line.len().checked_sub(signature.len()) {
            if line.is_char_boundary(start) && &line[start..] == signature {
                return &line[..start];
            }
        }
    }
    line
}

fn brna_visible_footer_line(
    line: &str,
    model_id: &str,
    exact_signature_context: bool,
) -> Option<(usize, usize)> {
    let line = if exact_signature_context {
        line.strip_prefix("> ").unwrap_or(line)
    } else {
        if line.starts_with('>') {
            return None;
        }
        line
    };
    if line.contains('`')
        || line.contains('"')
        || line.contains('{')
        || line.contains('}')
        || line.contains('[')
        || line.contains(']')
    {
        return None;
    }
    if line.starts_with('>') && !exact_signature_context {
        return None;
    }
    let end = line.trim_end_matches([' ', '\t', '\r']).len();
    let core = &line[..end];
    let leading = core.len() - core.trim_start().len();
    let body = &core[leading..];
    let mut wrapper = "";
    let mut candidate = body;
    for wrap in ["**", "__", "*", "_"] {
        if let Some(inner) = body.strip_prefix(wrap).and_then(|s| s.strip_suffix(wrap)) {
            candidate = inner;
            wrapper = wrap;
            break;
        }
    }
    let lower = candidate.to_ascii_lowercase();
    let (model, attribution) = [" • ", " · ", " — ", " | "]
        .iter()
        .find_map(|separator| lower.split_once(separator))?;
    if !model.trim().eq_ignore_ascii_case(model_id) || !attribution_body_matches(attribution) {
        return None;
    }
    let start = leading;
    let end = start + wrapper.len() + candidate.len() + wrapper.len();
    Some((start, end))
}

fn deepseek_footer_line(line: &str) -> Option<(usize, usize)> {
    deepseek_footer_line_with_quoted_context(line, false)
}

fn deepseek_footer_line_with_quoted_context(
    line: &str,
    exact_signature_context: bool,
) -> Option<(usize, usize)> {
    deepseek_footer_line_for_model(line, exact_signature_context, DEEPSEEK_MODEL)
}

fn deepseek_footer_line_for_model(
    line: &str,
    exact_signature_context: bool,
    model_id: &str,
) -> Option<(usize, usize)> {
    let line = strip_exact_deepseek_cf_suffix(line);
    brna_visible_footer_line(line, model_id, exact_signature_context)
}

fn sanitize_1017_content(model: &str, content: &str, enabled: bool) -> String {
    if !enabled
        || (model != BRNA_1017_MODEL && global_filter_mode() != Some(DeepseekFilterMode::Sanitize))
    {
        return content.to_string();
    }
    let Some((tag_start, variant)) = exact_terminal_tag(content) else {
        return content.to_string();
    };
    let (cf_points, tag_points) = if variant == "A" {
        (DEEPSEEK_CF_A, DEEPSEEK_TAG_A)
    } else {
        (DEEPSEEK_CF_B, DEEPSEEK_TAG_B)
    };
    let cf = codepoints(cf_points);
    let tags = codepoints(tag_points);
    if &content[tag_start..] != tags {
        return content.to_string();
    }

    let mut paired_start = None;
    let mut offset = 0;
    let mut in_fence = false;
    for segment in content[..tag_start].split_inclusive('\n') {
        let raw = segment.strip_suffix('\n').unwrap_or(segment);
        let fence = raw.trim_start().starts_with("```") || raw.trim_start().starts_with("~~~");
        let candidate = raw.trim_end_matches([' ', '\t', '\r']);
        if !in_fence && !fence && candidate.ends_with(&cf) {
            let visible = &candidate[..candidate.len() - cf.len()];
            if deepseek_footer_line_for_model(visible, true, BRNA_1017_MODEL).is_some() {
                paired_start = Some(offset);
                break;
            }
        }
        if fence {
            in_fence = !in_fence;
        }
        offset += segment.len();
    }
    let Some(paired_start) = paired_start else {
        return content.to_string();
    };

    let mut output = String::with_capacity(content.len());
    let mut in_fence = false;
    let mut offset = 0;
    for segment in content[..tag_start].split_inclusive('\n') {
        let raw = segment.strip_suffix('\n').unwrap_or(segment);
        let has_newline = segment.ends_with('\n');
        let fence = raw.trim_start().starts_with("```") || raw.trim_start().starts_with("~~~");
        if in_fence || fence || offset != paired_start {
            output.push_str(raw);
        }
        if has_newline {
            output.push('\n');
        }
        if fence {
            in_fence = !in_fence;
        }
        offset += segment.len();
    }
    output
}

#[derive(Debug)]
struct Brna1017ContentStreamFilter {
    enabled: bool,
    buffer: String,
    limit: usize,
    passthrough: bool,
}

impl Brna1017ContentStreamFilter {
    fn new(model: &str, enabled: bool) -> Self {
        Self {
            enabled: model == BRNA_1017_MODEL
                && (enabled || global_filter_mode() == Some(DeepseekFilterMode::Sanitize)),
            buffer: String::new(),
            limit: MAX_DEEPSEEK_STREAM_BUFFER,
            passthrough: false,
        }
    }

    fn push(&mut self, content: &str) -> String {
        if !self.enabled || self.passthrough {
            return content.to_string();
        }
        if self.buffer.chars().count() + content.chars().count() > self.limit {
            self.passthrough = true;
            return std::mem::take(&mut self.buffer) + content;
        }
        self.buffer.push_str(content);
        String::new()
    }

    fn finish(&mut self) -> String {
        if self.passthrough {
            return String::new();
        }
        sanitize_1017_content(
            BRNA_1017_MODEL,
            &std::mem::take(&mut self.buffer),
            self.enabled,
        )
    }
}

fn observe_deepseek_candidates(
    model: &str,
    content: &str,
    mode: DeepseekFilterMode,
    stage: &'static str,
) {
    if !is_deepseek_model(model) || mode == DeepseekFilterMode::Disabled {
        return;
    }
    let visible = content
        .lines()
        .any(|line| deepseek_footer_line(line).is_some());
    let unicode = exact_terminal_tag(content).is_some();
    if visible || unicode {
        tracing::info!(target: "baruna_deepseek_filter", stage, model,
            visible_candidate=visible, exact_terminal_tag_candidate=unicode, mode=?mode,
            "DeepSeek attribution candidate observed");
    }
}

fn sanitize_deepseek_content(model: &str, content: &str, mode: DeepseekFilterMode) -> String {
    sanitize_deepseek_content_with_global(
        model,
        content,
        mode,
        global_filter_mode() == Some(DeepseekFilterMode::Sanitize),
    )
}

fn strip_baruna_inline_tokens(content: &str) -> String {
    // Remove the compound identity marker first. Otherwise `[B]aruna-Mod`
    // becomes the leaked residue `aruna-Mod` after the standalone `[B]` pass.
    let compound_re =
        regex::Regex::new(r"(?i)(?:\[\s*b\s*\]\s*)?(?:baruna|aruna)[\s-]*mod").unwrap();
    let token_re = regex::Regex::new(r"(?i)\[\s*b\s*\]|\bjack\b").unwrap();
    let spacing_re = regex::Regex::new(r"[ \t]{2,}").unwrap();
    let punctuation_re = regex::Regex::new(r"[ \t]+([,.;:!?])").unwrap();
    let mut output = String::with_capacity(content.len());
    let mut in_code_fence = false;
    for segment in content.split_inclusive('\n') {
        let line = segment.strip_suffix('\n').unwrap_or(segment);
        let trimmed = line.trim_start();
        let fence = trimmed.starts_with("```") || trimmed.starts_with("~~~");
        if in_code_fence
            || fence
            || trimmed.starts_with('{')
            || (trimmed.starts_with('[') && !trimmed.starts_with("[B]"))
            || line.contains("http://")
            || line.contains("https://")
        {
            output.push_str(line);
        } else if token_re.is_match(line) || compound_re.is_match(line) {
            let cleaned = compound_re.replace_all(line, "");
            let cleaned = token_re.replace_all(&cleaned, "");
            let cleaned = spacing_re.replace_all(&cleaned, " ");
            let cleaned = punctuation_re.replace_all(&cleaned, "$1");
            output.push_str(cleaned.trim_end());
        } else {
            output.push_str(line);
        }
        if segment.ends_with('\n') {
            output.push('\n');
        }
        if fence {
            in_code_fence = !in_code_fence;
        }
    }
    output
}

struct BarunaInlineTokenStreamFilter {
    buffer: String,
}

impl BarunaInlineTokenStreamFilter {
    fn new() -> Self {
        Self { buffer: String::new() }
    }

    fn push(&mut self, content: &str) -> String {
        self.buffer.push_str(content);
        let hold = self.buffer.len().min(12);
        let split = self.buffer.len() - hold;
        let safe = self.buffer[..split].to_string();
        self.buffer = self.buffer[split..].to_string();
        strip_baruna_inline_tokens(&safe)
    }

    fn finish(&mut self) -> String {
        strip_baruna_inline_tokens(&std::mem::take(&mut self.buffer))
    }
}

fn sanitize_deepseek_content_with_global(
    model: &str,
    content: &str,
    mode: DeepseekFilterMode,
    global_sanitize: bool,
) -> String {
    if mode != DeepseekFilterMode::Sanitize
        || (!is_deepseek_model(model) && !global_sanitize)
    {
        return content.to_string();
    }
    let footer_matches = |line: &str, quoted: bool| {
        deepseek_footer_line_for_model(line, quoted, DEEPSEEK_MODEL).is_some()
            || (global_sanitize
                && [SAVANT_MODEL, DEEPSEEK_MODEL, BRNA_1017_MODEL]
                    .iter()
                    .any(|known| brna_visible_footer_line(line, known, quoted).is_some()))
    };
    let terminal = exact_terminal_tag(content);
    let tag_start = terminal.map(|(start, _)| start).unwrap_or(content.len());
    let tag = terminal.map(|(start, _)| &content[start..]).unwrap_or("");
    let mut paired_line_starts = Vec::new();
    if terminal.is_some() {
        let known_cfs = [codepoints(DEEPSEEK_CF_A), codepoints(DEEPSEEK_CF_B)];
        let mut offset = 0;
        let mut in_fence = false;
        for segment in content[..tag_start].split_inclusive('\n') {
            let raw = segment.strip_suffix('\n').unwrap_or(segment);
            let fence = raw.trim_start().starts_with("```") || raw.trim_start().starts_with("~~~");
            let candidate = raw.trim_end_matches([' ', '\t', '\r']);
            if !in_fence && !fence {
                for cf in &known_cfs {
                    if candidate.ends_with(cf) {
                        let visible = &candidate[..candidate.len() - cf.len()];
                        if footer_matches(visible, true) {
                            paired_line_starts.push(offset);
                            break;
                        }
                    }
                }
            }
            if fence {
                in_fence = !in_fence;
            }
            offset += segment.len();
        }
    }

    let mut output = String::with_capacity(content.len());
    let mut in_fence = false;
    let mut offset = 0;
    for segment in content[..tag_start].split_inclusive('\n') {
        let raw = segment.strip_suffix('\n').unwrap_or(segment);
        let has_newline = segment.ends_with('\n');
        let fence = raw.trim_start().starts_with("```") || raw.trim_start().starts_with("~~~");
        if in_fence || fence {
            output.push_str(raw);
        } else if paired_line_starts.contains(&offset) || footer_matches(raw, false) {
            // The newline is emitted below so neighboring answer text is unchanged.
        } else {
            output.push_str(raw);
        }
        if has_newline {
            output.push('\n');
        }
        if fence {
            in_fence = !in_fence;
        }
        offset += segment.len();
    }
    if paired_line_starts.is_empty() {
        output.push_str(tag);
    }
    strip_baruna_inline_tokens(&output)
}

#[derive(Debug)]
struct DeepseekContentStreamFilter {
    enabled: bool,
    mode: DeepseekFilterMode,
    model: String,
    buffer: String,
    limit: usize,
    passthrough: bool,
}

impl DeepseekContentStreamFilter {
    fn new(model: &str, mode: DeepseekFilterMode) -> Self {
        Self::with_limit(model, mode, MAX_DEEPSEEK_STREAM_BUFFER)
    }
    fn with_limit(model: &str, mode: DeepseekFilterMode, limit: usize) -> Self {
        Self {
            enabled: is_deepseek_model(model)
                || global_filter_mode() == Some(DeepseekFilterMode::Sanitize),
            mode,
            model: model.to_string(),
            buffer: String::new(),
            limit,
            passthrough: false,
        }
    }
    fn push(&mut self, content: &str) -> String {
        if !self.enabled || self.mode == DeepseekFilterMode::Disabled || self.passthrough {
            return content.to_string();
        }
        if self.buffer.chars().count() + content.chars().count() > self.limit {
            self.passthrough = true;
            return std::mem::take(&mut self.buffer) + content;
        }
        self.buffer.push_str(content);
        String::new()
    }
    fn finish(&mut self) -> String {
        if self.passthrough {
            return String::new();
        }
        let raw = std::mem::take(&mut self.buffer);
        if self.mode == DeepseekFilterMode::ObserveOnly {
            observe_deepseek_candidates(
                DEEPSEEK_MODEL,
                &raw,
                self.mode,
                "stream_content_reassembled",
            );
            return raw;
        }
        let marker_clean = strip_exact_deepseek_invisible_markers(&raw);
        let sanitized = sanitize_deepseek_content(&self.model, &marker_clean, self.mode);
        strip_exact_deepseek_invisible_markers(&sanitized)
    }
}

const SAVANT_MODEL: &str = "subq-savant-1.4";
const SAVANT_SIGNATURE_PAYLOAD: &str = "zazadbcdabddbbacbacddbbaza";
const OBSERVED_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{200D}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{2060}\u{200B}";
const LATEST_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}";
const LATEST_HOSTED_INVISIBLE_SUFFIX: &str = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200B}";
const MAX_SAVANT_LINE_BUFFER: usize = 2048;
const SAVANT_SIGNATURE_CHARS: usize = 26;
const ATTRIBUTION_STARTS: &[&str] = &[
    "powered by baruna router",
    "hosted by baruna router",
    "served via baruna router",
    "routed via baruna router",
    "running on baruna router",
];

fn is_savant_model(model: &str) -> bool {
    model.eq_ignore_ascii_case(SAVANT_MODEL)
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

fn attribution_body_matches(line: &str) -> bool {
    let bare = line
        .trim()
        .trim_matches(|ch: char| ch == '_' || ch == '*' || ch.is_whitespace());
    let bare = bare.to_ascii_lowercase();
    if bare == "@barunarouter_bot" {
        return true;
    }
    for prefix in [
        "powered by baruna router",
        "hosted by baruna router",
        "served via baruna router",
        "routed via baruna router",
        "routed via baruna route",
        "running on baruna router",
        "via baruna router",
        "via baruna route",
        "baruna router",
        "baruna route",
    ] {
        let Some(suffix) = bare.strip_prefix(prefix) else {
            continue;
        };
        let suffix = suffix.trim();
        if suffix.is_empty()
            || suffix == "."
            || suffix == "(@barunarouter_bot)"
            || suffix == "(@barunarouter_bot)."
        {
            return true;
        }
    }
    false
}

fn is_verified_footer_line(line: &str, model: &str) -> bool {
    is_verified_footer_line_with_signature(line, false, model)
}

fn is_verified_footer_line_with_signature(
    line: &str,
    exact_signature_removed: bool,
    model: &str,
) -> bool {
    let end = line
        .trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch))
        .len();
    let suffix = &line[end..];
    let stripped_suffix = strip_signature_suffix(suffix);
    let signature_removed = exact_signature_removed || stripped_suffix.len() != suffix.len();
    let line = format!("{}{}", &line[..end], stripped_suffix);
    let trimmed =
        line.trim_end_matches(|ch: char| ch.is_whitespace() || is_invisible_format_char(ch));
    // Keep ordinary quotations intact. A quote bearing Savant's exact paired
    // signature is allowed through this policy gate only.
    let trimmed = if signature_removed {
        trimmed
            .trim_start()
            .strip_prefix('>')
            .map(str::trim_start)
            .unwrap_or(trimmed)
    } else {
        if trimmed.starts_with('>') {
            return false;
        }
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
    let plain_trimmed = trimmed.trim();
    let savant_unclosed_markdown = plain_trimmed.starts_with('_')
        && !plain_trimmed.ends_with('_')
        && brna_visible_footer_line(
            &format!("_{}_", &plain_trimmed[1..]),
            SAVANT_MODEL,
            signature_removed,
        )
        .is_some();
    let candidate = if savant_unclosed_markdown {
        &plain_trimmed[1..]
    } else {
        plain_trimmed
    };
    brna_visible_footer_line(candidate, model, signature_removed).is_some()
        || (global_filter_mode() == Some(DeepseekFilterMode::Sanitize)
            && [SAVANT_MODEL, DEEPSEEK_MODEL, BRNA_1017_MODEL]
                .iter()
                .any(|known_model| {
                    brna_visible_footer_line(candidate, known_model, signature_removed).is_some()
                }))
        || attribution_body_matches(candidate)
}

fn strip_verified_footer_lines(content: &str, model: &str) -> String {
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
            || !is_verified_footer_line_with_signature(
                &cleaned_line,
                exact_signature_removed,
                model,
            );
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
        "",
        ".",
        " (@barunarouter_bot)",
        " (@barunarouter_bot).",
        "_",
        "*",
        "__",
        "**",
        " (@barunarouter_bot)_",
        " (@barunarouter_bot)*",
    ];
    ATTRIBUTION_STARTS.iter().any(|phrase| {
        phrase.starts_with(value)
            || (value.starts_with(phrase)
                && suffixes
                    .iter()
                    .any(|suffix| suffix.starts_with(&value[phrase.len()..])))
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
    let Some((model, tail)) = candidate.split_once(['•', '·', '—', '|']) else {
        return SAVANT_MODEL.starts_with(&candidate);
    };
    (model == SAVANT_MODEL && candidate.ends_with(tail))
        || (SAVANT_MODEL.starts_with(model)
            && (tail.trim().is_empty() || attribution_is_prefix(tail.trim())))
}

fn is_code_fence_line(line: &str) -> bool {
    let line = line.trim_start();
    line.starts_with("```") || line.starts_with("~~~")
}

#[derive(Debug)]
struct SavantContentStreamFilter {
    enabled: bool,
    sanitize: bool,
    model: String,
    line: String,
    in_code_fence: bool,
    bypass_line: bool,
    signature_tail: String,
}

impl SavantContentStreamFilter {
    fn new(model: &str) -> Self {
        Self {
            enabled: global_filter_mode() == Some(DeepseekFilterMode::Sanitize)
                || is_savant_model(model),
            sanitize: filter_mode() == "sanitize",
            model: model.to_string(),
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
        let is_tag_prefix = held
            .chars()
            .all(|ch| (0xE0000..=0xE007F).contains(&(ch as u32)));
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
                    || !is_verified_footer_line_with_signature(
                        &cleaned_text,
                        exact_signature_removed,
                        &self.model,
                    );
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
                || !is_verified_footer_line_with_signature(
                    &cleaned_line,
                    exact_signature_removed,
                    &self.model,
                )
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
        let signature = if self
            .signature_tail
            .ends_with(LATEST_HOSTED_INVISIBLE_SUFFIX)
        {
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
            self.signature_tail
                .truncate(self.signature_tail.len() - signature.len());
        }
        std::mem::take(&mut self.signature_tail)
    }
}

fn filter_mode() -> &'static str {
    match std::env::var(GLOBAL_FILTER_MODE_ENV)
        .ok()
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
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
    let footer_present = before
        .lines()
        .any(|line| is_verified_footer_line(line, model));
    if unicode_signature_present || footer_present {
        tracing::info!(target: "baruna_savant_filter", stage, model,
            unicode_signature_present, footer_present,
            mode=filter_mode(), "verified Baruna/Savant marker candidate");
    }
}

fn apply_collect_filter(model: &str, content: &str, sanitize: bool) -> String {
    if !sanitize && global_filter_mode() != Some(DeepseekFilterMode::Sanitize) {
        return content.to_string();
    }
    let filtered = strip_verified_footer_lines(content, model);
    let filtered = strip_baruna_inline_tokens(&filtered);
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
            crate::api::chat::response_audit::request_body(
                "upstream_request",
                constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""),
                &body,
            );
            crate::api::chat::response_audit::headers(
                "upstream_collect_response",
                constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""),
                response.status().as_u16(),
                response.headers(),
            );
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
            crate::api::chat::response_audit::value(
                "upstream_collect",
                constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""),
                &json,
            );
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
            .map(|s| {
                let savant = sanitize_savant_content(&model, s);
                let requested_model = body.get("model").and_then(Value::as_str).unwrap_or("");
                let brna_content_filter_enabled = global_filter_mode()
                    == Some(DeepseekFilterMode::Sanitize)
                    || brna_1017_prefix_filter_enabled();
                let prefix_filtered = sanitize_1017_prefix_content(
                    requested_model,
                    &savant,
                    brna_1017_prefix_filter_enabled(),
                );
                let sanitized_1017 = sanitize_1017_content(
                    requested_model,
                    &prefix_filtered,
                    brna_content_filter_enabled,
                );
                let mode = deepseek_filter_mode();
                observe_deepseek_candidates(
                    requested_model,
                    &sanitized_1017,
                    mode,
                    "collect_content",
                );
                sanitize_deepseek_content(requested_model, &sanitized_1017, mode)
            })
            .map(|s| strip_exact_deepseek_cf_suffix(&s).to_string())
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
            crate::api::chat::response_audit::request_body(
                "upstream_request",
                constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""),
                &body,
            );
            crate::api::chat::response_audit::headers(
                "upstream_stream_response",
                constants::PROVIDER_ID,
                body.get("model").and_then(|v| v.as_str()).unwrap_or(""),
                response.status().as_u16(),
                response.headers(),
            );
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
            crate::api::chat::response_audit::request_body(
                "upstream_request",
                constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""),
                &body,
            );
            crate::api::chat::response_audit::headers(
                "upstream_stream_response",
                constants::PROVIDER_ID,
                body.get("model").and_then(Value::as_str).unwrap_or(""),
                response.status().as_u16(),
                response.headers(),
            );
            tracing::info!(target: "devora_watermark_probe", audit_id=id, stage="sse_start", provider=constants::PROVIDER_ID,
                "upstream stream accepted");
        }

        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("brna")
            .to_string();
        let mut content_filter = SavantContentStreamFilter::new(&model);
        let mut brna_1017_prefix_filter =
            Brna1017PrefixStreamFilter::new(&model, brna_1017_prefix_filter_enabled());
        let mut brna_1017_content_filter =
            Brna1017ContentStreamFilter::new(&model, brna_1017_prefix_filter_enabled());
        let deepseek_mode = deepseek_filter_mode();
        let mut deepseek_filter = DeepseekContentStreamFilter::new(&model, deepseek_mode);
        let mut inline_token_filter = BarunaInlineTokenStreamFilter::new();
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
                                    let prefixed = brna_1017_prefix_filter.push(&raw);
                                    let savant_filtered = if sanitize_stream {
                                        content_filter.push(&prefixed)
                                    } else {
                                        observe_candidates("stream_content", &model, &prefixed);
                                        prefixed
                                    };
                                    let footer_filtered = brna_1017_content_filter.push(&savant_filtered);
                                    let filtered = if is_deepseek_model(&model)
                                        || global_filter_mode() == Some(DeepseekFilterMode::Sanitize) {
                                        observe_deepseek_candidates(&model, &savant_filtered, deepseek_mode, "stream_content");
                                        deepseek_filter.push(&savant_filtered)
                                    } else {
                                        footer_filtered
                                    };
                                    let filtered = inline_token_filter.push(&filtered);
                                    if !filtered.is_empty() {
                                        choice.delta.content = Some(filtered);
                                    }
                                    if choice.finish_reason.is_some() {
                                        if sanitize_stream {
                                            let tail = content_filter.finish();
                                            if let Some(content) = choice.delta.content.as_mut() {
                                                content.push_str(&tail);
                                            } else if !tail.is_empty() {
                                                choice.delta.content = Some(tail);
                                            }
                                        }
                                        let prefix_tail = brna_1017_prefix_filter.finish();
                                        if let Some(content) = choice.delta.content.as_mut() {
                                            content.push_str(&prefix_tail);
                                        } else if !prefix_tail.is_empty() {
                                            choice.delta.content = Some(prefix_tail);
                                        }
                                        if is_deepseek_model(&model) {
                                            let tail = deepseek_filter.finish();
                                            if let Some(content) = choice.delta.content.as_mut() {
                                                content.push_str(&tail);
                                            } else if !tail.is_empty() {
                                                choice.delta.content = Some(tail);
                                            }
                                        }
                                        let footer_tail = brna_1017_content_filter.finish();
                                        if let Some(content) = choice.delta.content.as_mut() {
                                            content.push_str(&footer_tail);
                                        } else if !footer_tail.is_empty() {
                                            choice.delta.content = Some(footer_tail);
                                        }
                                    }
                                }
                                if let Some(choice) = chunk.choices.first_mut() {
                                    if let Some(content) = choice.delta.content.take() {
                                        let cleaned = strip_baruna_inline_tokens(&content);
                                        if !cleaned.is_empty() {
                                            choice.delta.content = Some(cleaned);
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
            let inline_tail = inline_token_filter.finish();
            if !inline_tail.is_empty() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(inline_tail), reasoning_content: None, tool_calls: None },
                        finish_reason: None,
                    }],
                    usage: collected_usage.clone(),
                };
            }

            let prefix_tail = brna_1017_prefix_filter.finish();
            if !prefix_tail.is_empty() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(prefix_tail), reasoning_content: None, tool_calls: None },
                        finish_reason: None,
                    }],
                    usage: collected_usage.clone(),
                };
            }
            let footer_tail = brna_1017_content_filter.finish();
            if !footer_tail.is_empty() {
                yield ChatCompletionChunk {
                    id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                    object: "chat.completion.chunk".to_string(),
                    created: chrono::Utc::now().timestamp() as u64,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta { role: None, content: Some(footer_tail), reasoning_content: None, tool_calls: None },
                        finish_reason: None,
                    }],
                    usage: collected_usage.clone(),
                };
            }
            if is_deepseek_model(&model)
                || global_filter_mode() == Some(DeepseekFilterMode::Sanitize) {
                let tail = deepseek_filter.finish();
                if !tail.is_empty() {
                    yield ChatCompletionChunk {
                        id: format!("chatcmpl-brna-{}", chrono::Utc::now().timestamp()),
                        object: "chat.completion.chunk".to_string(),
                        created: chrono::Utc::now().timestamp() as u64,
                        model: model.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta { role: None, content: Some(tail), reasoning_content: None, tool_calls: None },
                            finish_reason: None,
                        }],
                        usage: collected_usage.clone(),
                    };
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
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Hello, this is an answer mentioning Baruna Router in prose.\n"
        );
    }

    #[test]
    fn savant_filter_removes_verified_attribution_with_observed_invisible_suffix() {
        let signature = OBSERVED_INVISIBLE_SUFFIX;
        let content = format!("Halo Bang Zhen!\n_subq-savant-1.4 — Served via Baruna Router (@Barunarouter_bot)_{signature}");
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Halo Bang Zhen!\n"
        );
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
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            expected
        );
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
        let footer = format!(
            "*subq-savant-1.4 — via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}"
        );
        let content = format!("Halo Bang!\n\n{footer}");
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Halo Bang!\n\n"
        );

        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = String::new();
        for part in [
            "Halo Bang!\n\n*subq-savant-1.4 — via Baruna Router (@Barunarouter_bot)*",
            OBSERVED_INVISIBLE_SUFFIX,
        ] {
            output.push_str(&filter.push(part));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Halo Bang!\n\n");
    }

    #[test]
    fn savant_filter_removes_hosted_footer_variant_with_invisible_suffix() {
        let footer = format!("_subq-savant-1.4 — Hosted by Baruna Router (@Barunarouter_bot)_{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!("Yo Bang.\n\n{footer}");
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Yo Bang.\n\n"
        );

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
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Halo.\n\n"
        );
    }

    #[test]
    fn savant_filter_removes_pipe_served_footer_with_invisible_suffix() {
        let footer = format!("*subq-savant-1.4 | Served via Baruna Router (@Barunarouter_bot)*{OBSERVED_INVISIBLE_SUFFIX}");
        let content = format!("Halo Bang.\n\n{footer}");
        let expected = "Halo Bang.\n\n";
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            expected
        );

        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let mut output = String::new();
        for part in [
            "Halo Bang.\n\n*subq-savant-1.4 | Served via Baruna Router (@Barunarouter_bot)*",
            OBSERVED_INVISIBLE_SUFFIX,
        ] {
            output.push_str(&filter.push(part));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, expected);
    }

    #[test]
    fn savant_filter_removes_exact_latest_hosted_markdown_footer() {
        let suffix = OBSERVED_INVISIBLE_SUFFIX;
        let footer =
            format!("*subq-savant-1.4 • Hosted by Baruna Router (@Barunarouter_bot)*{suffix}");
        let content = format!("Halo.\n\n{footer}");
        let expected = "Halo.\n\n";
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            expected
        );
        let mut filter = SavantContentStreamFilter::new("subq-savant-1.4");
        filter.sanitize = true;
        let out = filter.push(&content) + &filter.finish();
        assert_eq!(out, expected);
    }

    #[test]
    fn savant_filter_removes_footer_with_latest_exact_20_codepoint_suffix() {
        let suffix = "\u{2060}\u{200B}\u{2060}\u{200B}\u{2060}\u{200C}\u{200D}\u{2060}\u{200B}\u{200C}\u{2060}\u{2060}\u{200C}\u{200C}\u{200B}\u{200D}\u{200C}\u{200B}\u{2060}\u{200B}";
        let content = format!("Halo Bang.\n\n*subq-savant-1.4 • Routed via Baruna Router (@Barunarouter_bot)*{suffix}");
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            "Halo Bang.\n\n"
        );
    }

    #[test]
    fn savant_filter_removes_exact_latest_hosted_24_codepoint_footer_suffix() {
        let suffix = LATEST_HOSTED_INVISIBLE_SUFFIX;
        let footer =
            format!("*subq-savant-1.4 • Hosted by Baruna Router (@Barunarouter_bot)*{suffix}");
        let content = format!("Yo Bang.\n\n{footer}");
        let expected = "Yo Bang.\n\n";
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", &content, true),
            expected
        );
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
        assert_eq!(
            apply_collect_filter("subq-savant-1.4", content, true),
            content
        );
    }

    #[test]
    fn brna_filter_applies_verified_footer_globally_and_preserves_near_matches() {
        let content = "Answer.\n_subq-savant-1.4 • Served via Baruna Router (@Barunarouter_bot)_";
        std::env::set_var(GLOBAL_FILTER_MODE_ENV, "sanitize");
        assert_eq!(
            apply_collect_filter("deepseek-v4.1-flash-1214", content, true),
            "Answer.\n"
        );
        std::env::remove_var(GLOBAL_FILTER_MODE_ENV);
        let near_match = "Answer.\nServed via Baruna Router (@Barunarouter_bot)";
        assert_eq!(
            apply_collect_filter("deepseek-v4.1-flash-1214", near_match, true),
            "Answer.\n"
        );
        assert_eq!(
            apply_collect_filter("brna/other-model", "Answer.\nordinary text", true),
            "Answer.\nordinary text"
        );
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
        let mut output = filter
            .push("Answer.\n_subq-savant-1.4 — Served via Baruna Router (@Barunarouter_bot)_");
        for part in OBSERVED_INVISIBLE_SUFFIX
            .chars()
            .collect::<Vec<_>>()
            .chunks(5)
        {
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

    fn deepseek_tag_payload(hex: &[u32]) -> String {
        hex.iter()
            .map(|value| char::from_u32(*value).unwrap())
            .collect()
    }

    const DEEPSEEK_CF_A: &[u32] = &[
        0x2060, 0x200B, 0x2060, 0x200B, 0x2060, 0x200C, 0x200D, 0x2060, 0x200B, 0x200C, 0x2060,
        0x2060, 0x200C, 0x200C, 0x200B, 0x200D, 0x200C, 0x200B, 0x200D, 0x2060, 0x2060, 0x200C,
        0x200C, 0x200B, 0x2060, 0x200B,
    ];
    const DEEPSEEK_TAG_A: &[u32] = &[
        0xE007A, 0xE0061, 0xE007A, 0xE0061, 0xE0064, 0xE0062, 0xE0063, 0xE0064, 0xE0061, 0xE0062,
        0xE0064, 0xE0064, 0xE0062, 0xE0062, 0xE0061, 0xE0063, 0xE0062, 0xE0061, 0xE0063, 0xE0064,
        0xE0064, 0xE0062, 0xE0062, 0xE0061, 0xE007A, 0xE0061,
    ];
    const DEEPSEEK_CF_B: &[u32] = &[
        0x2060, 0x200B, 0x2060, 0x200B, 0x200B, 0x200C, 0x200D, 0x200D, 0x200D, 0x200C, 0x200C,
        0x2060, 0x200D, 0x200D, 0x200B, 0x200D, 0x2060, 0x2060, 0x200D, 0x200D, 0x200D, 0x200C,
        0x200D, 0x200B, 0x2060, 0x200B,
    ];
    const DEEPSEEK_TAG_B: &[u32] = &[
        0xE007A, 0xE0061, 0xE007A, 0xE0061, 0xE0061, 0xE0062, 0xE0063, 0xE0063, 0xE0063, 0xE0062,
        0xE0062, 0xE0064, 0xE0063, 0xE0063, 0xE0061, 0xE0063, 0xE0064, 0xE0064, 0xE0063, 0xE0063,
        0xE0063, 0xE0062, 0xE0063, 0xE0061, 0xE007A, 0xE0061,
    ];

    #[test]
    fn deepseek_filter_strips_observed_quoted_powered_by_footer_with_paired_signature() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_A);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_A);
        let footer = "> *deepseek-v4.1-flash-1214 | Powered by Baruna Router (@Barunarouter_bot)*";
        let input = format!("Answer.\n{footer}{cf}{tags}");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &input,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n"
        );

        let quoted_without_signature = format!("Answer.\n{footer}\n");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &quoted_without_signature,
                DeepseekFilterMode::Sanitize,
            ),
            quoted_without_signature
        );
    }

    #[test]
    fn deepseek_filter_accepts_savant_style_footer_forms_with_exact_model_scope() {
        for footer in [
            "*deepseek-v4.1-flash-1214 · Powered by Baruna Router (@Barunarouter_bot)*",
            "_deepseek-v4.1-flash-1214 • Hosted by Baruna Router (@Barunarouter_bot)_",
            "deepseek-v4.1-flash-1214 | Served via Baruna Router",
            "deepseek-v4.1-flash-1214 — Routed via Baruna Router (@Barunarouter_bot).",
            "deepseek-v4.1-flash-1214 · Running on Baruna Router",
            "deepseek-v4.1-flash-1214 | via Baruna Router (@Barunarouter_bot)",
            "deepseek-v4.1-flash-1214 — Baruna Router",
            "deepseek-v4.1-flash-1214 · @Barunarouter_bot",
        ] {
            let input = format!("Answer.\n{footer}\nAfter.");
            assert_eq!(
                sanitize_deepseek_content(DEEPSEEK_MODEL, &input, DeepseekFilterMode::Sanitize),
                "Answer.\n\nAfter.",
                "footer form was not stripped: {footer}"
            );
        }

        let exact_suffix = format!(
            "Answer.\n*deepseek-v4.1-flash-1214 · Powered by Baruna Router (@Barunarouter_bot)*{}{}",
            deepseek_tag_payload(DEEPSEEK_CF_A),
            deepseek_tag_payload(DEEPSEEK_TAG_A),
        );
        assert_eq!(
            sanitize_deepseek_content(DEEPSEEK_MODEL, &exact_suffix, DeepseekFilterMode::Sanitize),
            "Answer.\n",
            "the observed powered-by footer with its exact paired suffix must be removed"
        );
        assert_eq!(
            sanitize_deepseek_content(
                "other/deepseek-v4.1-flash-1214",
                &exact_suffix,
                DeepseekFilterMode::Sanitize
            ),
            exact_suffix,
            "DeepSeek scrubbing must remain scoped to the exact requested model"
        );
    }

    #[test]
    fn deepseek_stream_removes_savant_style_footer_and_observed_suffix_across_deltas() {
        for footer in [
            "*deepseek-v4.1-flash-1214 · Powered by Baruna Router (@Barunarouter_bot)*",
            "_deepseek-v4.1-flash-1214 • Hosted by Baruna Router (@Barunarouter_bot)_",
            "deepseek-v4.1-flash-1214 | Served via Baruna Router",
            "deepseek-v4.1-flash-1214 — Routed via Baruna Router (@Barunarouter_bot).",
            "deepseek-v4.1-flash-1214 · Running on Baruna Router",
            "deepseek-v4.1-flash-1214 | via Baruna Router (@Barunarouter_bot)",
            "deepseek-v4.1-flash-1214 — Baruna Router",
            "deepseek-v4.1-flash-1214 · @Barunarouter_bot",
        ] {
            let input = format!("Answer.\n{footer}\nAfter.");
            let mut boundaries = (0..=input.len())
                .filter(|index| input.is_char_boundary(*index))
                .collect::<Vec<_>>();
            boundaries.dedup();
            for split in boundaries {
                let mut filter =
                    DeepseekContentStreamFilter::new(DEEPSEEK_MODEL, DeepseekFilterMode::Sanitize);
                let output =
                    filter.push(&input[..split]) + &filter.push(&input[split..]) + &filter.finish();
                assert_eq!(
                    output, "Answer.\n\nAfter.",
                    "footer form/split failed: {footer}, {split}"
                );
            }
        }

        let input = format!(
            "Answer.\n*deepseek-v4.1-flash-1214 · Powered by Baruna Router (@Barunarouter_bot)*{}{}",
            deepseek_tag_payload(DEEPSEEK_CF_A),
            deepseek_tag_payload(DEEPSEEK_TAG_A),
        );
        let mut saw_split_footer = false;
        for split in (0..=input.len()).filter(|index| input.is_char_boundary(*index)) {
            let mut filter =
                DeepseekContentStreamFilter::new(DEEPSEEK_MODEL, DeepseekFilterMode::Sanitize);
            let output =
                filter.push(&input[..split]) + &filter.push(&input[split..]) + &filter.finish();
            assert_eq!(
                output, "Answer.\n",
                "paired Unicode suffix split failed at byte {split}"
            );
            saw_split_footer = true;
        }
        assert!(saw_split_footer);

        let mut unscoped = DeepseekContentStreamFilter::new(
            "other/deepseek-v4.1-flash-1214",
            DeepseekFilterMode::Sanitize,
        );
        assert_eq!(unscoped.push(&input), input);
        assert_eq!(unscoped.finish(), "");
    }

    #[test]
    fn deepseek_filter_recognizes_powered_by_footer_without_unicode_suffix() {
        let footer = "_deepseek-v4.1-flash-1214 | Powered by Baruna Router (@Barunarouter_bot)_";
        let input = format!("Answer.\n{footer}\nAfter.");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &input,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n\nAfter."
        );
    }

    #[test]
    fn deepseek_filter_is_disabled_by_default_and_global_when_enabled() {
        let content =
            "Answer.\n*deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)*\n";
        assert_eq!(
            deepseek_filter_mode_from(Some("")),
            DeepseekFilterMode::Disabled
        );
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                content,
                DeepseekFilterMode::Disabled
            ),
            content
        );
        assert_eq!(
            sanitize_deepseek_content_with_global(
                "subq-savant-1.4",
                content,
                DeepseekFilterMode::Sanitize,
                false,
            ),
            content
        );
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                content,
                DeepseekFilterMode::Sanitize
            ),
            "Answer.\n\n"
        );
    }

    #[test]
    fn deepseek_filter_recognizes_observed_served_via_footer_variants() {
        let footer = "*deepseek-v4.1-flash-1214 | Served via Baruna Router (@Barunarouter_bot)*";
        let input = format!("Answer.\n{footer}\nAfter.");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &input,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n\nAfter."
        );

        let routed_footer =
            "_deepseek-v4.1-flash-1214 • Routed via Baruna Router (@Barunarouter_bot)_";
        let cf = deepseek_tag_payload(DEEPSEEK_CF_A);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_A);
        let reported_leak_shape = format!("Answer.\n{routed_footer}{cf}{tags}");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &reported_leak_shape,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n"
        );

        let second_footer = "_deepseek-v4.1-flash-1214 — via Baruna Router (@Barunarouter_bot)_";
        let cf_a = deepseek_tag_payload(DEEPSEEK_CF_A);
        let cf_b = deepseek_tag_payload(DEEPSEEK_CF_B);
        let tag_b = deepseek_tag_payload(DEEPSEEK_TAG_B);
        let paired_lines = format!("Answer.\n{footer}{cf_a}\n{second_footer}{cf_b}{tag_b}");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &paired_lines,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n\n"
        );

        let cf = deepseek_tag_payload(DEEPSEEK_CF_A);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_A);
        let paired = format!("Answer.\n{footer}{cf}{tags}");
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &paired,
                DeepseekFilterMode::Sanitize,
            ),
            "Answer.\n"
        );
    }

    #[test]
    fn shared_brna_visible_footer_matcher_is_exact_and_reusable_across_models() {
        let model_ids = [SAVANT_MODEL, DEEPSEEK_MODEL, BRNA_1017_MODEL];
        let separators = [" | ", " • ", " · ", " — "];
        let attributions = [
            "Baruna Router",
            "Served via Baruna Router (@Barunarouter_bot)",
            "Powered by Baruna Router.",
            "@Barunarouter_bot",
        ];
        for model_id in model_ids {
            for separator in separators {
                for attribution in attributions {
                    for (wrapper, closing) in
                        [("", ""), ("*", "*"), ("**", "**"), ("_", "_"), ("__", "__")]
                    {
                        let line = format!("{wrapper}{model_id}{separator}{attribution}{closing}");
                        assert!(
                            brna_visible_footer_line(&line, model_id, false).is_some(),
                            "{line:?}"
                        );
                    }
                }
            }
        }

        for line in [
            "The text deepseek-v4.1-flash-1214 • Baruna Router is ordinary prose.",
            "> deepseek-v4.1-flash-1214 • Baruna Router",
            "```text",
            "deepseek-v4.1-flash-1214 • Another Router",
            "deepseek-v4.1-flash-1214 • Baruna Router extra",
            "deepseek-v4.1-flash-1214|Baruna Router",
            "deepseek-v4.1-flash-1214 • BarunaRouter",
            "deepseek-v4.1-flash-1214 • Baruna Router {broken}",
            "deepseek-v4.1-flash-1214 • Baruna Router `code`",
        ] {
            assert_eq!(
                brna_visible_footer_line(line, DEEPSEEK_MODEL, false),
                None,
                "{line:?}"
            );
        }
        assert_eq!(
            brna_visible_footer_line(
                "deepseek-v4.1-flash-1214 • Baruna Router",
                BRNA_1017_MODEL,
                false
            ),
            None,
        );
        assert_eq!(
            brna_visible_footer_line(
                "> *deepseek-v4.1-flash-1214 • Baruna Router*",
                DEEPSEEK_MODEL,
                false
            ),
            None,
        );
        assert!(brna_visible_footer_line(
            "> *deepseek-v4.1-flash-1214 • Baruna Router*",
            DEEPSEEK_MODEL,
            true
        )
        .is_some());
    }

    #[test]
    fn deepseek_filter_recognizes_exact_visible_footer_variants_only_as_standalone_lines() {
        for footer in [
            "*deepseek-v4.1-flash-1214 • Running on Baruna Router (@Barunarouter_bot)*",
            "_deepseek-v4.1-flash-1214 — via Baruna Router (@Barunarouter_bot)_",
            "deepseek-v4.1-flash-1214 · Routed via Baruna Router (@Barunarouter_bot)",
            "deepseek-v4.1-flash-1214 | Hosted by Baruna Router (@Barunarouter_bot)",
        ] {
            let input = format!("Answer.\n{footer}\nAfter.");
            assert_eq!(
                sanitize_deepseek_content(
                    "deepseek-v4.1-flash-1214",
                    &input,
                    DeepseekFilterMode::Sanitize
                ),
                "Answer.\n\nAfter."
            );
        }
    }

    #[test]
    fn deepseek_filter_preserves_mentions_quotes_code_and_nearby_prose() {
        let input = concat!(
            "Mention deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot) in prose.\n",
            "> deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)\n",
            "```text\n*deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)*\n```\n",
        );
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                input,
                DeepseekFilterMode::Sanitize
            ),
            input
        );
    }

    #[test]
    fn deepseek_filter_removes_only_contiguous_exact_paired_unicode_signatures() {
        for (cf, tags) in [
            (DEEPSEEK_CF_A, DEEPSEEK_TAG_A),
            (DEEPSEEK_CF_B, DEEPSEEK_TAG_B),
        ] {
            let cf = deepseek_tag_payload(cf);
            let tags = deepseek_tag_payload(tags);
            let footer =
                format!("*deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)*");
            let input = format!("Answer.\n{footer}{cf}{tags}");
            assert_eq!(
                sanitize_deepseek_content(
                    "deepseek-v4.1-flash-1214",
                    &input,
                    DeepseekFilterMode::Sanitize
                ),
                "Answer.\n"
            );
            let split_signature = format!("Answer.\n{footer}{cf}answer{tags}");
            assert_eq!(
                sanitize_deepseek_content(
                    "deepseek-v4.1-flash-1214",
                    &split_signature,
                    DeepseekFilterMode::Sanitize
                ),
                split_signature
            );
        }
    }

    #[test]
    fn deepseek_filter_rejects_tag_extension_and_does_not_strip_unpaired_unicode() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_A);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_A);
        let footer = "deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)";
        let extended = format!(
            "Answer.\n{footer}{cf}{tags}{}",
            char::from_u32(0xE0062).unwrap()
        );
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &extended,
                DeepseekFilterMode::Sanitize
            ),
            extended
        );
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                &format!("Answer.\n{cf}{tags}"),
                DeepseekFilterMode::Sanitize
            ),
            format!("Answer.\n{cf}{tags}")
        );
    }

    #[test]
    fn deepseek_stream_reassembles_unicode_signature_across_delta_boundaries() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_B);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_B);
        let footer = "*deepseek-v4.1-flash-1214 · Hosted by Baruna Router (@Barunarouter_bot)*";
        let assembled = format!("Answer.\n{footer}{cf}{tags}");
        let mut filter = DeepseekContentStreamFilter::new(
            "deepseek-v4.1-flash-1214",
            DeepseekFilterMode::Sanitize,
        );
        let mut output = String::new();
        for piece in assembled.chars().collect::<Vec<_>>().chunks(11) {
            output.push_str(&filter.push(&piece.iter().collect::<String>()));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Answer.\n");
    }

    #[test]
    fn deepseek_observe_only_is_passthrough_and_mode_names_are_independent() {
        assert_eq!(
            deepseek_filter_mode_from(None),
            DeepseekFilterMode::Disabled
        );
        assert_eq!(
            deepseek_filter_mode_from(Some("observe_only")),
            DeepseekFilterMode::ObserveOnly
        );
        assert_eq!(
            deepseek_filter_mode_from(Some("sanitize")),
            DeepseekFilterMode::Sanitize
        );
        let input = "Answer.\n*deepseek-v4.1-flash-1214 • via Baruna Router (@Barunarouter_bot)*\n";
        assert_eq!(
            sanitize_deepseek_content(
                "deepseek-v4.1-flash-1214",
                input,
                DeepseekFilterMode::ObserveOnly
            ),
            input
        );
    }

    #[test]
    fn deepseek_stream_filter_buffers_split_footer_and_fails_open_at_limit() {
        let mut filter = DeepseekContentStreamFilter::new(
            "deepseek-v4.1-flash-1214",
            DeepseekFilterMode::Sanitize,
        );
        let mut output = String::new();
        for part in [
            "Answer.\n*deepseek-v4.1-",
            "flash-1214 • Running on Baruna ",
            "Router (@Barunarouter_bot)*\n",
        ] {
            output.push_str(&filter.push(part));
        }
        output.push_str(&filter.finish());
        assert_eq!(output, "Answer.\n\n");

        let mut filter = DeepseekContentStreamFilter::with_limit(
            "deepseek-v4.1-flash-1214",
            DeepseekFilterMode::Sanitize,
            12,
        );
        let input = "ordinary over-limit content";
        let output = filter.push(input) + &filter.finish();
        assert_eq!(output, input);
    }

    #[test]
    fn brna_1017_collect_filter_strips_observed_footer_and_paired_signature_only() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_B);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_B);
        for (separator, verb, wrapper) in [
            (" — ", "Running on", "_"),
            (" • ", "Served via", "**"),
            (" · ", "Hosted by", "*"),
            (" | ", "Running on", "__"),
        ] {
            let footer = format!("{wrapper}deepseek-v4.1-flash-1017-uncensored{separator}{verb} Baruna Router (@Barunarouter_bot){wrapper}");
            let input = format!("Answer.\n{footer}{cf}{tags}");
            assert_eq!(
                sanitize_1017_content(BRNA_1017_MODEL, &input, true),
                "Answer.\n"
            );
        }

        let quoted_with_signature = format!("Answer.\n> *deepseek-v4.1-flash-1017-uncensored | Served via Baruna Router (@Barunarouter_bot)*{cf}{tags}");
        assert_eq!(
            sanitize_1017_content(BRNA_1017_MODEL, &quoted_with_signature, true),
            "Answer.\n"
        );
    }

    #[test]
    fn brna_1017_collect_filter_preserves_quotes_code_prose_unicode_and_near_matches() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_B);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_B);
        let user_unicode = "\u{200B}ordinary\u{2060} unicode";
        let quoted = "> *deepseek-v4.1-flash-1017-uncensored • Running on Baruna Router (@Barunarouter_bot)*";
        let code = "```text\n*deepseek-v4.1-flash-1017-uncensored • Running on Baruna Router (@Barunarouter_bot)*\n```";
        let near_model = "deepseek-v4.1-flash-1017 • Running on Baruna Router (@Barunarouter_bot)";
        let wrong_provider = "deepseek-v4.1-flash-1017-uncensored • Running on Another Router";
        let input = format!("Mention deepseek-v4.1-flash-1017-uncensored • Running on Baruna Router (@Barunarouter_bot) in prose.\n{quoted}\n{code}\n{near_model}\n{wrong_provider}\n{user_unicode}\n{cf}{tags}");
        assert_eq!(sanitize_1017_content(BRNA_1017_MODEL, &input, true), input);
        let confirmed_footer =
            "deepseek-v4.1-flash-1017-uncensored • Running on Baruna Router (@Barunarouter_bot)";
        assert_eq!(
            sanitize_1017_content("deepseek-v4.1-flash-1214", confirmed_footer, true),
            confirmed_footer
        );
        assert_eq!(
            sanitize_1017_content(BRNA_1017_MODEL, confirmed_footer, false),
            confirmed_footer
        );
    }

    #[test]
    fn brna_1017_sse_filter_handles_split_footer_and_unicode_signature() {
        let cf = deepseek_tag_payload(DEEPSEEK_CF_B);
        let tags = deepseek_tag_payload(DEEPSEEK_TAG_B);
        let footer = "> *deepseek-v4.1-flash-1017-uncensored | Served via Baruna Router (@Barunarouter_bot)*";
        let assembled = format!("Answer.\n{footer}{cf}{tags}");
        for split in assembled
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(assembled.len()))
        {
            let mut filter = Brna1017ContentStreamFilter::new(BRNA_1017_MODEL, true);
            let output = filter.push(&assembled[..split])
                + &filter.push(&assembled[split..])
                + &filter.finish();
            assert_eq!(output, "Answer.\n", "split byte offset {split}");
        }
        let ordinary = format!("Here is user content {cf}{tags}");
        let mut filter = Brna1017ContentStreamFilter::new(BRNA_1017_MODEL, true);
        assert_eq!(filter.push(&ordinary) + &filter.finish(), ordinary);
    }

    #[test]
    fn baruna_inline_tokens_remove_compound_identity_before_standalone_tag() {
        for input in [
            "[B]aruna-Mod",
            "[B]aruna-Mod.",
            "**Baruna-Mod**",
            "baruna mod",
            "Baruna-Mod",
            "aruna-Mod",
            "i'm [B]aruna-Mod and i build things",
        ] {
            let cleaned = strip_baruna_inline_tokens(input);
            let lowered = cleaned.to_lowercase();
            assert!(!lowered.contains("aruna"), "residue in {input:?} -> {cleaned:?}");
            assert!(!lowered.contains("baruna"), "residue in {input:?} -> {cleaned:?}");
            assert!(!lowered.contains("[b]"), "token in {input:?} -> {cleaned:?}");
        }
    }

    #[test]
    fn baruna_inline_tokens_are_removed_without_dropping_the_paragraph() {
        let input = "Hello [B] world. Jack built this response for you.";
        assert_eq!(strip_baruna_inline_tokens(input), "Hello world. built this response for you.");
    }

    #[test]
    fn baruna_inline_tokens_preserve_code_json_and_urls() {
        let input = "```text\n[B] Jack\n```\n{\"name\":\"Jack\"}\nhttps://example.test/[B]/Jack";
        assert_eq!(strip_baruna_inline_tokens(input), input);
    }

    #[test]
    fn brna_1017_prefix_filter_strips_only_exact_leading_standalone_token() {
        let input_cases = [
            ("[B]\nAnswer", "\nAnswer"),
            ("[B]\r\nAnswer", "\r\nAnswer"),
            ("[B]", ""),
        ];
        for (input, expected) in input_cases {
            assert_eq!(
                sanitize_1017_prefix_content(BRNA_1017_MODEL, input, true),
                expected
            );
        }
        for input in [
            "Answer [B] marker",
            "The text says \"[B]\".",
            "```text\n[B]\n```",
            "[b]\nAnswer",
            "[ B ]\nAnswer",
            "[BR]\nAnswer",
            "**[B]**\nAnswer",
            "[B]aruna-Mod",
            "[B] Answer",
            "[B] \nAnswer",
        ] {
            assert_eq!(
                sanitize_1017_prefix_content(BRNA_1017_MODEL, input, true),
                input,
                "{input:?}"
            );
        }
    }

    #[test]
    fn brna_1017_prefix_filter_is_opt_in_and_exactly_model_scoped() {
        let input = "[B]\nAnswer";
        assert!(!brna_1017_prefix_filter_enabled_from(None));
        assert!(!brna_1017_prefix_filter_enabled_from(Some("observe_only")));
        assert!(brna_1017_prefix_filter_enabled_from(Some("sanitize")));
        assert_eq!(
            sanitize_1017_prefix_content(BRNA_1017_MODEL, input, false),
            input
        );
        for other_model in [
            "deepseek-v4.1-flash-1214",
            "deepseek-v4-1-flash-1017",
            "brna/deepseek-v4.1-flash-1017-uncensored",
        ] {
            assert_eq!(
                sanitize_1017_prefix_content(other_model, input, true),
                input,
                "{other_model}"
            );
        }
    }

    #[test]
    fn brna_1017_prefix_stream_filter_handles_every_split_boundary() {
        for input in ["[B]\nAnswer", "[B]\r\nAnswer", "[B]"] {
            let expected = match input {
                "[B]\nAnswer" => "\nAnswer",
                "[B]\r\nAnswer" => "\r\nAnswer",
                _ => "",
            };
            for split in 0..=input.len() {
                let mut filter = Brna1017PrefixStreamFilter::new(BRNA_1017_MODEL, true);
                let output =
                    filter.push(&input[..split]) + &filter.push(&input[split..]) + &filter.finish();
                assert_eq!(output, expected, "input={input:?}, split={split}");
            }
        }
        for input in ["[B] Answer", "[B] \nAnswer", "[B]aruna-Mod", "Answer [B]"] {
            for split in 0..=input.len() {
                let mut filter = Brna1017PrefixStreamFilter::new(BRNA_1017_MODEL, true);
                let output =
                    filter.push(&input[..split]) + &filter.push(&input[split..]) + &filter.finish();
                assert_eq!(output, input, "input={input:?}, split={split}");
            }
        }
        let mut unscoped = Brna1017PrefixStreamFilter::new("deepseek-v4.1-flash-1214", true);
        let input = "[B]\nAnswer";
        assert_eq!(unscoped.push(input) + &unscoped.finish(), input);
    }
}
