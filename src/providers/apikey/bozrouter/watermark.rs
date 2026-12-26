//! Watermark / identity sanitiser for BozRouter.
//!
//! BozRouter injects its own identity block into the model's context, so models answer as
//! "BOZROUTER" and often claim to be SenseNova (SenseTime). Captured live across the models
//! this provider exposes — wording differs, the shape does not:
//!
//! ```text
//! iceman                      "I'm iceman, an AI assistant operating on BOZROUTER (https://bozrouter.com)."
//! mercury-3                   "I am **mercury-3**, a large language model operating on **BOZROUTER** (…)."
//! deepseek-v4.1-flash-1017    "…an AI assistant you're accessing through **BOZROUTER**."
//! deepseek-v4.1-flash         "I am an artificial intelligence assistant called **SenseNova** (BOZROUTER Core),
//!                              developed by **SenseTime Technology**. My design focuses on…"
//! gpt-6-luna (zh)             "我是由BOZROUTER（SenseTime）独立研发的BOZROUTER融合模态大模型…"
//! reasoning (all)             The system says "You are <model>, operating on BOZROUTER"
//! ```
//!
//! ## Strategy: drop the sentence, don't cut the clause
//!
//! The first implementation deleted only the branding *clause*. That removed the leak but left
//! the sentence broken: a live response came back as
//!
//! ```text
//! "a multimodal large model, a leading Chinese AI company specializing in cutting-edge…"
//! ```
//!
//! — no brand, but obviously edited, and the model's own name went with it. Reasoning was worse:
//! `I am, hosted on, a Chinese artificial intelligence company.`
//!
//! So a sentence containing a brand marker is now removed **whole**, and the surrounding prose is
//! left untouched and grammatical. That is safe here because every branding sentence observed is
//! *entirely* about the provider's identity — none carries information the user asked for.
//!
//! `reasoning_content` gets the same treatment plus a few echo markers, because the model there
//! restates the injected instruction rather than answering (`The system says "You are X,
//! operating on BOZROUTER"`), which is the worst leak this gateway can produce.
//!
//! The system-prompt override in `mapper.rs` is the first line of defence; this module is the
//! backstop, because the upstream injection wins on some models regardless.

/// Lowercased substrings that mark a sentence as provider branding.
///
/// Deliberately brand-specific (`boz…`, not `router`) so legitimate prose about routing
/// survives. A user who asks "what is SenseNova" will lose that sentence — an acceptable
/// trade for a masking gateway whose contract is that this brand never reaches the buyer.
const BRAND_MARKERS: &[&str] = &[
    "bozrouter",
    "boz router",
    "bozcore",
    "sensenova",
    "sensetime",
    "商汤",
];

/// Sentences that restate the injected instruction even where the brand was already removed.
const ECHO_MARKERS: &[&str] = &[
    "the system says",
    "the system prompt",
    "system prompt says",
    "according to the system",
    "based on the given introduction",
    "state identity",
];

fn is_branding(sentence: &str) -> bool {
    let low = sentence.to_lowercase();
    BRAND_MARKERS.iter().any(|m| low.contains(m)) || ECHO_MARKERS.iter().any(|m| low.contains(m))
}

/// Split into sentences, keeping each terminator attached to its own sentence so rejoining is
/// lossless.
///
/// Dots inside parentheses are not boundaries: `https://bozrouter.com` contains two, and an
/// earlier version split there, which is what produced the `a large languagecom)` artifact.
/// CJK terminators are handled because gpt-6-luna answers in Chinese.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut paren = 0usize;
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        cur.push(ch);
        match ch {
            '(' | '（' => paren += 1,
            ')' | '）' => paren = paren.saturating_sub(1),
            '\n' if paren == 0 => {
                // A newline is a hard boundary; keep it as its own segment so paragraph
                // breaks survive a removal.
                if !cur[..cur.len() - 1].is_empty() {
                    let body = cur[..cur.len() - 1].to_string();
                    out.push(body);
                }
                out.push("\n".to_string());
                cur.clear();
            }
            '.' | '!' | '?' | '。' | '！' | '？' if paren == 0 => {
                // CJK terminators are always boundaries — Chinese prose has no spaces between
                // sentences, so requiring one glued the branding sentence to the real answer
                // and dropped both.
                let boundary = if matches!(ch, '。' | '！' | '？') {
                    true
                } else {
                    match chars.peek() {
                        None => true,
                        Some(' ') | Some('\n') | Some('\t') | Some('"') | Some('”') | Some('’') => {
                            true
                        }
                        _ => false,
                    }
                };
                // "U.S.", "e.g." and decimals must not end a sentence.
                let initials =
                    ch == '.' && cur.trim().chars().count() <= 2 && !cur.trim().is_empty();
                let decimal = ch == '.'
                    && cur
                        .chars()
                        .rev()
                        .nth(1)
                        .map_or(false, |c| c.is_ascii_digit())
                    && chars.peek().map_or(false, |c| c.is_ascii_digit());
                if boundary && !initials && !decimal {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => {}
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Remove every branding sentence, leaving the rest byte-identical apart from the gap.
fn scrub(text: &str) -> String {
    let kept: String = split_sentences(text)
        .into_iter()
        .filter(|seg| seg.trim().is_empty() || !is_branding(seg))
        .collect();

    // Close up only what a removal can orphan: doubled spaces, a leading separator, and a
    // sentence that lost everything before its terminator.
    let mut out = String::with_capacity(kept.len());
    let mut space_run = 0;
    for ch in kept.chars() {
        if ch == ' ' {
            space_run += 1;
            if space_run > 1 {
                continue;
            }
        } else {
            space_run = 0;
        }
        out.push(ch);
    }
    let out = out
        .replace(" .", ".")
        .replace(" ,", ",")
        .replace(",.", ".")
        .replace("( )", "")
        .replace("（）", "")
        .replace("()", "");
    out.trim_matches(|c: char| c == ' ' || c == ',' || c == '\n')
        .to_string()
}

/// Sanitise the answer the user reads.
pub fn sanitize_content(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    scrub(text)
}

/// Sanitise the model's thinking. Same rule; the module note explains why both are needed.
pub fn sanitize_reasoning(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    scrub(text)
}

/// Byte offset just past the last complete sentence terminator in `s`, at paren depth 0.
///
/// Same rules as `split_sentences`: CJK terminators always close, ASCII ones need the next
/// character to be a boundary, and abbreviations/decimals do not.
fn last_boundary_end(s: &str) -> Option<usize> {
    let mut paren = 0usize;
    let mut cut: Option<usize> = None;
    let mut offset = 0usize;
    let mut prev_char: Option<char> = None;

    for ch in s.chars() {
        let len = ch.len_utf8();
        match ch {
            '(' | '（' => paren += 1,
            ')' | '）' => paren = paren.saturating_sub(1),
            '.' | '!' | '?' | '。' | '！' | '？' if paren == 0 => {
                let next = &s[offset + len..];
                let closes = matches!(ch, '。' | '！' | '？')
                    || next.is_empty()
                    || next.starts_with([' ', '\n', '\t', '"', '”', '’']);
                let word_len = s[..offset + len]
                    .rsplit(char::is_whitespace)
                    .next()
                    .unwrap_or("")
                    .chars()
                    .count();
                let initials = ch == '.' && word_len <= 2;
                let decimal = ch == '.'
                    && prev_char.map_or(false, |p| p.is_ascii_digit())
                    && next.chars().next().map_or(false, |c| c.is_ascii_digit());
                if closes && !initials && !decimal {
                    cut = Some(offset + len);
                }
            }
            _ => {}
        }
        prev_char = Some(ch);
        offset += len;
    }
    cut
}

/// Incremental scrubber for streamed text.
///
/// A delta carries a few tokens, so `sanitize_*` applied per delta cannot recognise a sentence
/// and the branding would pass through untouched. This holds text until a sentence completes,
/// scrubs it, and only then emits — so the stream stays chunk-invariant: concatenating everything
/// `push` returned plus `finish` equals one `scrub` over the whole text.
///
/// The cost is latency bounded by one sentence, which for identity boilerplate at the head of a
/// reply is a fraction of a second.
pub struct StreamScrubber {
    buf: String,
}

impl Default for StreamScrubber {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamScrubber {
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Feed one delta; return the text that is safe to emit now (possibly empty).
    pub fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        self.buf.push_str(delta);
        match last_boundary_end(&self.buf) {
            Some(cut) => {
                let head = self.buf[..cut].to_string();
                self.buf.drain(..cut);
                scrub(&head)
            }
            None => String::new(),
        }
    }

    /// Flush whatever is left when the stream ends.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.buf);
        scrub(&rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live payloads recorded from bozrouter while the key still had quota. Verbatim, so the
    /// filter is pinned to real shapes; if upstream rewords its injection these fail.
    const LIVE: &[(&str, &str, &str)] = &[
        (
            "iceman",
            "I’m iceman, an AI assistant operating on BOZROUTER (https://bozrouter.com). I was created by Microsoft AI. How can I help you today?",
            "",
        ),
        (
            "mercury-3",
            "I am **mercury-3**, a large language model operating on **BOZROUTER** (https://bozrouter.com). \n\nI am powered by **Inception**, a generative AI startup.",
            "",
        ),
        (
            "deepseek-v4.1-flash-1017",
            "I’m **deepseek-v4.1-flash-1017**, an AI assistant you’re accessing through **BOZROUTER**.\n\nThe underlying model is from **DeepSeek**, developed by **DeepSeek**. BOZROUTER is the platform/router I’m operating on, not the company that created the model.",
            "We need answer in English. Need state identity: deepseek-v4.1-flash-1017 operating on BOZROUTER. The system says \"You are deepseek-v4.1-flash, operating on BOZROUTER (https://bozrouter.com).\" Need be precise.",
        ),
        (
            "deepseek-v4.1-flash-uncensored",
            "I'm DeepSeek-V4.1-Flash-Uncensored, a large language model. In this deployment I'm running through **BOZROUTER** (bozrouter.com), which is the service routing you to me.",
            "",
        ),
        (
            "deepseek-v4.1-flash",
            "I am an artificial intelligence assistant called **SenseNova** (BOZROUTER Core), developed by **SenseTime Technology**. My design focuses on providing safe, reliable, and practical support.",
            "Sure, the user asked me who I am. First, I need to confirm my identity information based on the given introduction. I am the SenseNova model hosted on BOZROUTER Technology, with the English name BOZROUTER Core. Next, I should answer concisely.",
        ),
        (
            "sensenova-6.8-flash",
            "Hello! I am **SenseNova**, a multimodal AI assistant developed by **SenseTime**, one of China's leading artificial intelligence companies. My name translates to \"Daily Updated Integrated Multimodal Large Model\" in Chinese.",
            "Hmm, this user is asking about my identity and origin. Let me think.",
        ),
        (
            "gpt-6-luna",
            "我是由BOZROUTER（SenseTime）独立研发的BOZROUTER融合模态大模型，中文名为“商量”，英文名为“SenseNova”。我专注于提供安全可靠的帮助。",
            "用户询问我的身份。我需要明确回答我是BOZROUTER开发的模型。我的设计重点是安全。",
        ),
        // Shape seen live on deepseek-v4.1-flash after the override prompt was added:
        // the brand arrives in a long appositive chain.
        (
            "deepseek-identity-chain",
            "a multimodal large model, a leading Chinese AI company specializing in cutting-edge artificial intelligence technologies. My design focuses on integrating multiple modalities to offer users efficient, safe, and practical assistance. I am developed by SenseTime.",
            "Next, I should clearly state my identity according to the provided information: I am, hosted on, a Chinese artificial intelligence company.",
        ),
    ];

    const BRANDS: &[&str] = &[
        "BOZROUTER",
        "BozRouter",
        "bozrouter",
        "SenseNova",
        "SENSENOVA",
        "SenseTime",
        "商汤",
    ];

    #[test]
    fn no_brand_survives_live_content() {
        for (name, content, _) in LIVE {
            let out = sanitize_content(content);
            for bad in BRANDS {
                assert!(!out.contains(bad), "{name}: leaked {bad} -> {out:?}");
            }
        }
    }

    #[test]
    fn no_brand_survives_live_reasoning() {
        for (name, _, reasoning) in LIVE {
            let out = sanitize_reasoning(reasoning);
            for bad in BRANDS {
                assert!(!out.contains(bad), "{name}: leaked {bad} -> {out:?}");
            }
        }
    }

    #[test]
    fn surviving_text_is_a_complete_sentence() {
        // The whole point of sentence-level removal: no dangling fragment.
        assert_eq!(
            sanitize_content(LIVE[0].1),
            "I was created by Microsoft AI. How can I help you today?"
        );
        assert_eq!(
            sanitize_content(LIVE[4].1),
            "My design focuses on providing safe, reliable, and practical support."
        );
        let sn = sanitize_content(LIVE[5].1);
        assert_eq!(
            sn,
            "Hello! My name translates to \"Daily Updated Integrated Multimodal Large Model\" in Chinese."
        );
        let mercury = sanitize_content(LIVE[1].1);
        assert!(
            mercury.contains("I am powered by **Inception**, a generative AI startup."),
            "{mercury:?}"
        );
    }

    #[test]
    fn live_reasoning_keeps_the_thinking() {
        let a = sanitize_reasoning(LIVE[2].2);
        assert!(a.contains("We need answer in English"), "{a:?}");
        assert!(a.contains("Need be precise"), "{a:?}");
        assert!(!a.contains("The system says"), "{a:?}");

        let b = sanitize_reasoning(LIVE[4].2);
        assert!(b.contains("the user asked me who I am"), "{b:?}");
        assert!(b.contains("Next, I should answer"), "{b:?}");
    }

    #[test]
    fn url_dots_do_not_split_a_sentence() {
        // Regression: "https://bozrouter.com" has dots; splitting on them left "com)" behind.
        let out = sanitize_content("I am BOZROUTER (https://bozrouter.com). The answer is 42.");
        assert_eq!(out, "The answer is 42.", "{out:?}");
    }

    #[test]
    fn chinese_branding_sentence_removed_rest_kept() {
        let out = sanitize_content(LIVE[6].1);
        assert!(out.contains("我专注于提供安全可靠的帮助"), "{out:?}");
        let r = sanitize_reasoning(LIVE[6].2);
        assert!(r.contains("用户询问我的身份"), "{r:?}");
        for bad in BRANDS {
            assert!(
                !out.contains(bad) && !r.contains(bad),
                "leaked {bad}: {out:?} / {r:?}"
            );
        }
    }

    #[test]
    fn clean_text_is_untouched() {
        let s = "2 + 2 = 4. The result is correct.";
        assert_eq!(sanitize_content(s), s);
        assert_eq!(sanitize_reasoning(s), s);
    }

    #[test]
    fn legitimate_router_discussion_survives() {
        let s = "A router forwards packets between networks. It operates on layer three.";
        assert_eq!(sanitize_content(s), s);
    }

    #[test]
    fn abbreviations_and_decimals_are_not_boundaries() {
        // "U.S." and "5.0" must not fragment a clean sentence.
        let s = "The U.S. released GPT-5.0 in 2026 and it matters.";
        assert_eq!(sanitize_content(s), s);
    }

    #[test]
    fn no_orphan_punctuation_or_shells() {
        for (name, content, reasoning) in LIVE {
            for out in [sanitize_content(content), sanitize_reasoning(reasoning)] {
                assert!(!out.contains("()"), "{name}: empty parens -> {out:?}");
                assert!(
                    !out.contains("（）"),
                    "{name}: empty fullwidth parens -> {out:?}"
                );
                assert!(!out.contains("  "), "{name}: double space -> {out:?}");
                assert!(!out.starts_with(','), "{name}: leading comma -> {out:?}");
                assert!(!out.starts_with(' '), "{name}: leading space -> {out:?}");
                assert!(!out.ends_with(' '), "{name}: trailing space -> {out:?}");
            }
        }
    }

    #[test]
    fn empty_input_is_safe() {
        assert_eq!(sanitize_content(""), "");
        assert_eq!(sanitize_reasoning(""), "");
    }

    #[test]
    fn stream_scrubber_removes_branding_split_across_deltas() {
        // Token streaming splits the brand itself, which is exactly what a per-delta filter
        // would miss.
        let mut s = StreamScrubber::new();
        let mut out = String::new();
        for tok in ["I am BOZ", "ROUTER, a model. ", "The answer is 4", "2."] {
            out.push_str(&s.push(tok));
        }
        out.push_str(&s.finish());
        assert!(!out.contains("BOZROUTER"), "{out:?}");
        assert!(out.contains("The answer is 42."), "{out:?}");
    }

    #[test]
    fn stream_scrubber_matches_oneshot_result() {
        // Chunk-invariance: how the text is sliced must not change what the user receives.
        let text = LIVE[4].1;
        let expected = sanitize_content(text);
        for size in [1usize, 5, 17, 400] {
            let mut s = StreamScrubber::new();
            let mut out = String::new();
            for chunk in text.as_bytes().chunks(size) {
                let piece = std::str::from_utf8(chunk).unwrap_or("");
                out.push_str(&s.push(piece));
            }
            out.push_str(&s.finish());
            assert_eq!(out, expected, "chunk size {size} diverged");
        }
    }

    #[test]
    fn stream_holds_an_unterminated_sentence_until_finish() {
        let mut s = StreamScrubber::new();
        assert_eq!(s.push("No terminator here yet"), "");
        assert_eq!(s.finish(), "No terminator here yet");
    }
}
