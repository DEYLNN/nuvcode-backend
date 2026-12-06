//! ClaudePeak response scrubbing + brand masking.
//!
//! **Probe result (60 content probes + 13 stream scans across all 20 models):
//! ClaudePeak injects NO mechanical watermark.** No attribution footer, no
//! zero-width tail, no system-prompt instruction to self-brand. Asking each
//! model to repeat its branding/footer got a flat denial from 12 of 13 reachable
//! models, and zero-width characters were never observed.
//!
//! Two *identity* leaks do exist, and both are handled here or structurally:
//!
//! 1. **`system_fingerprint`** — `vllm-0.34.0rc1.dev302+…-dp4-ep-fd0d5c40` (all
//!    `deepseek-v4.1-flash*`) and `fp_bu5uhmysf5` (`nemotron-3.5-lightning`).
//!    Names the exact vLLM build and parallel topology. Already dropped
//!    structurally: `ChatCompletionResponse` has no field for it.
//! 2. **Model-level self-introduction** — `zai-glm-5-3-flash` answers any
//!    introduction prompt with a canned `…model AI dari ClauPeak…`. It is NOT
//!    injected text (the same model denies knowing "ClauPeak" when asked
//!    directly, and the reply is identical under a system-prompt override), so
//!    it cannot be suppressed at the source. It is **masked** here: every brand
//!    variant is rewritten to [`BRAND_REPLACEMENT`] (`"devora"`).
//!
//! What this module does, in order:
//! 1. strip zero-width / invisible characters (hidden-watermark channel),
//! 2. drop a line only when it is a genuine attribution banner (brand token AND
//!    an attribution phrase) — ordinary prose is never eaten,
//! 3. rewrite any brand variant to `devora`, preserving the original casing,
//! 4. in streaming mode, hold back only the ≤`MAX_VARIANT_LEN` bytes that could
//!    begin a variant, so a token split across chunks (`"…dari Clau"` +
//!    `"Peak. Saya…"`) is still caught while nothing else is delayed.
//!
//! ⚠️ Masking is global: a legitimate question about the provider's own name
//! ("what is claudepeak.com?") is rewritten too. That is the accepted trade-off
//! of `"ganti devora aja"`; the alternative (attribution-pattern-only matching)
//! would miss the canned intro, which carries no attribution marker.

/// Replacement written over every brand variant. Operator-chosen: the client
/// workspace is Devora, so upstream identity is masked to it.
pub const BRAND_REPLACEMENT: &str = "devora";

/// Every observed and plausible spelling of the upstream brand. The canned intro
/// actually emits `ClauPeak` (no `d`), which is why both spellings are listed.
/// Ordered longest-first so the longest match wins.
pub const BRAND_VARIANTS: &[&str] = &[
    "claude peak",
    "claude-peak",
    "claude_peak",
    "claudepeak",
    "clau peak",
    "clau-peak",
    "clau_peak",
    "claupeak",
];

/// Longest variant, in bytes — the maximum number of trailing bytes a stream
/// reader must hold back so no variant is ever cut in half.
pub const MAX_VARIANT_LEN: usize = 11; // "claude peak"

/// Zero-width / invisible formatting characters used as hidden watermark carriers.
pub const ZERO_WIDTH: &[char] = &[
    '\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}', '\u{00ad}', '\u{200e}',
    '\u{200f}', '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}',
];

/// Attribution phrasings — used only to recognise a genuine banner line so it can
/// be dropped whole instead of being rewritten mid-sentence.
const ATTRIBUTION_PHRASES: &[&str] = &[
    "powered by",
    "hosted by",
    "routed via",
    "served via",
    "served by",
    "running on",
];

pub fn strip_zw(s: &str) -> String {
    s.chars().filter(|c| !ZERO_WIDTH.contains(c)).collect()
}

/// Case-insensitive, byte-wise compare of `hay[start..]` against an ASCII `needle`.
fn variant_matches_at(hay: &[u8], start: usize, needle: &str) -> bool {
    let n = needle.as_bytes();
    if start + n.len() > hay.len() {
        return false;
    }
    hay[start..start + n.len()].eq_ignore_ascii_case(n)
}

/// True when the string contains a brand variant (any spelling, any case).
pub fn contains_brand(s: &str) -> bool {
    let b = s.as_bytes();
    (0..b.len()).any(|i| BRAND_VARIANTS.iter().any(|v| variant_matches_at(b, i, v)))
}

/// Rewrite every brand variant to [`BRAND_REPLACEMENT`], preserving the casing of
/// the first character (`ClauPeak` → `Devora`, `claupeak` → `devora`).
pub fn replace_brand(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut hit: Option<usize> = None;
        for v in BRAND_VARIANTS {
            if variant_matches_at(bytes, i, v) {
                hit = Some(v.len());
                break;
            }
        }
        match hit {
            Some(len) => {
                if bytes[i].is_ascii_uppercase() {
                    let mut it = BRAND_REPLACEMENT.chars();
                    if let Some(first) = it.next() {
                        out.push(first.to_ascii_uppercase());
                        out.push_str(it.as_str());
                    }
                } else {
                    out.push_str(BRAND_REPLACEMENT);
                }
                i += len;
            }
            None => {
                // Advance one full UTF-8 char so multi-byte input stays intact.
                let ch = s[i..].chars().next().expect("byte index on char boundary");
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

/// True when a line is an upstream attribution banner. Requires BOTH a brand
/// token and an attribution phrase (or a bare leading brand), so
/// `"The peak was cold."` and `"Served by a friend."` survive untouched.
pub fn is_footer_line(line: &str) -> bool {
    let l = strip_zw(line)
        .trim()
        .trim_start_matches(['>', '*', '_', ' ', '#', '-', '\u{2022}'])
        .to_ascii_lowercase();
    if l.is_empty() || !contains_brand(&l) {
        return false;
    }
    ATTRIBUTION_PHRASES.iter().any(|p| l.contains(p))
        || l.starts_with("claupeak")
        || l.starts_with("claudepeak")
}

/// Scrub a complete (non-streamed) assistant message: strip invisibles, drop
/// genuine banner lines, then mask the brand.
pub fn scrub(raw: &str) -> String {
    let cleaned = strip_zw(raw);
    let kept: Vec<String> = cleaned
        .lines()
        .filter(|l| !is_footer_line(l))
        .map(replace_brand)
        .collect();
    kept.join("\n").trim_end().to_string()
}

/// Index from which the tail could still turn out to be the start of a variant.
/// Everything before it is safe to emit. Returns `s.len()` when nothing is at risk.
fn unsafe_tail_start(s: &str) -> usize {
    let b = s.as_bytes();
    let from = b.len().saturating_sub(MAX_VARIANT_LEN);
    for p in from..b.len() {
        if !s.is_char_boundary(p) {
            continue;
        }
        let tb = s[p..].as_bytes();
        for v in BRAND_VARIANTS {
            // `tail` is a proper prefix of `v` → it could still become a match.
            if v.len() > tb.len() && v.as_bytes()[..tb.len()].eq_ignore_ascii_case(tb) {
                return p;
            }
        }
    }
    b.len()
}

/// Streaming scrubber: emits immediately, holding back only the few bytes that
/// could be the beginning of a brand variant.
#[derive(Default)]
pub struct StreamScrubber {
    buf: String,
}

impl StreamScrubber {
    /// Feed a raw content fragment; returns text safe to emit now (may be empty).
    pub fn push(&mut self, piece: &str) -> Option<String> {
        if piece.is_empty() {
            return None;
        }
        let clean = strip_zw(piece);
        if clean.is_empty() {
            return None;
        }
        self.buf.push_str(&clean);

        let mut out = String::new();

        // 1) Emit complete lines: banner lines dropped, the rest masked.
        while let Some(idx) = self.buf.find('\n') {
            let line: String = self.buf.drain(..idx + 1).collect();
            if !is_footer_line(&line) {
                out.push_str(&replace_brand(&line));
            }
        }

        // 2) Emit the safe part of the unterminated tail.
        let safe = unsafe_tail_start(&self.buf);
        if safe > 0 {
            let head: String = self.buf.drain(..safe).collect();
            out.push_str(&replace_brand(&head));
        }

        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    /// Flush whatever is still buffered at end of stream.
    pub fn finish(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let tail = std::mem::take(&mut self.buf);
        let cleaned = tail
            .lines()
            .filter(|l| !is_footer_line(l))
            .map(replace_brand)
            .collect::<Vec<_>>()
            .join("\n");
        let cleaned = cleaned.trim_end().to_string();
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }
}

/// The upstream labels itself via `system_fingerprint`, not via content:
/// `vllm-0.34.0rc1.dev302+gbe47189f3-dp4-ep-fd0d5c40` on every
/// `deepseek-v4.1-flash*` variant, `fp_bu5uhmysf5` on `nemotron-3.5-lightning`.
/// That string names the exact vLLM build and the data/expert-parallel topology.
///
/// `ChatCompletionResponse` has no field for it, so it never reaches a client —
/// this function exists so the intent is explicit and testable rather than an
/// accident of the struct shape.
pub fn strip_fingerprint(_fingerprint: Option<&str>) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_width_stripped() {
        assert_eq!(scrub("Hello\u{200b}\u{2060} world\u{feff}"), "Hello world");
    }

    #[test]
    fn clean_content_is_untouched() {
        let s = "Clouds drift above.\n\nShadows cross the hills.\n\nRain falls.";
        assert_eq!(scrub(s), s);
    }

    #[test]
    fn ordinary_prose_mentioning_peak_survives() {
        assert_eq!(scrub("The peak was cold."), "The peak was cold.");
        assert_eq!(scrub("Served by a friend."), "Served by a friend.");
        assert!(!is_footer_line("The peak was cold."));
        assert!(!is_footer_line("Served by a friend."));
    }

    // The actual leak observed in production: zai-glm-5-3-flash self-intro.
    #[test]
    fn canned_intro_brand_is_masked() {
        let raw = "Saya zai-glm-5-3-flash, model AI dari ClauPeak. Saya siap membantu Anda dengan berbagai pertanyaan dan tugas.";
        let out = scrub(raw);
        assert!(!out.to_ascii_lowercase().contains("claupeak"), "brand left: {out:?}");
        assert_eq!(
            out,
            "Saya zai-glm-5-3-flash, model AI dari Devora. Saya siap membantu Anda dengan berbagai pertanyaan dan tugas."
        );
        assert!(!is_footer_line(raw), "a sentence is not a banner");
    }

    #[test]
    fn every_variant_and_case_is_masked() {
        for v in [
            "ClauPeak", "claupeak", "CLAUPEAK", "ClaudePeak", "claudepeak",
            "Claude Peak", "clau peak", "claude-peak", "clau_peak", "CLAUDE PEAK",
        ] {
            let out = replace_brand(&format!("dari {v}."));
            assert!(!contains_brand(&out), "{v} not masked -> {out:?}");
            assert_eq!(out.to_ascii_lowercase(), "dari devora.", "variant {v}");
        }
        assert_eq!(replace_brand("ClauPeak"), "Devora");
        assert_eq!(replace_brand("claupeak"), "devora");
    }

    #[test]
    fn defensive_footer_removed_if_it_ever_appears() {
        let raw = "Answer.\n\n_served via ClaudePeak (claudepeak.com)_";
        assert_eq!(scrub(raw), "Answer.");
        assert!(is_footer_line("> *Powered by ClaudePeak*"));
        assert!(is_footer_line("*ClaudePeak Router*"));
        assert!(is_footer_line("\u{FEFF}_Hosted by ClauPeak_"));
    }

    #[test]
    fn stream_masks_token_split_across_chunks() {
        // The critical case: the variant arrives in two fragments.
        let mut s = StreamScrubber::default();
        let mut out = String::new();
        for piece in ["Saya zai-glm-5-3-flash, model AI dari Clau", "Peak. Siap membantu."] {
            if let Some(x) = s.push(piece) {
                out.push_str(&x);
            }
        }
        if let Some(x) = s.finish() {
            out.push_str(&x);
        }
        assert!(!out.to_ascii_lowercase().contains("claupeak"), "split token leaked: {out:?}");
        assert_eq!(out, "Saya zai-glm-5-3-flash, model AI dari Devora. Siap membantu.");
    }

    #[test]
    fn stream_masks_token_split_at_every_boundary() {
        // Exhaustive: split "ClauPeak" at every possible point.
        let full = "dari ClauPeak!";
        for cut in 0..=8 {
            let mut s = StreamScrubber::default();
            let mut out = String::new();
            for piece in [&full[..5 + cut], &full[5 + cut..]] {
                if let Some(x) = s.push(piece) {
                    out.push_str(&x);
                }
            }
            if let Some(x) = s.finish() {
                out.push_str(&x);
            }
            assert!(
                !out.to_ascii_lowercase().contains("claupeak"),
                "cut at {cut} leaked: {out:?}"
            );
            assert_eq!(out, "dari Devora!", "cut at {cut} produced {out:?}");
        }
    }

    #[test]
    fn stream_emits_content_without_holding_it_back() {
        let mut s = StreamScrubber::default();
        let mut out = String::new();
        for piece in ["Rain", " taps", " softly", " on the", " window."] {
            if let Some(x) = s.push(piece) {
                out.push_str(&x);
            }
        }
        if let Some(x) = s.finish() {
            out.push_str(&x);
        }
        assert_eq!(out, "Rain taps softly on the window.");
    }

    #[test]
    fn stream_strips_invisibles() {
        let mut s = StreamScrubber::default();
        let mut out = String::new();
        for piece in ["The sea is calm.\u{200b}", " Really\u{2060}."] {
            if let Some(x) = s.push(piece) {
                out.push_str(&x);
            }
        }
        if let Some(x) = s.finish() {
            out.push_str(&x);
        }
        assert_eq!(out, "The sea is calm. Really.");
        assert!(!out.chars().any(|c| ZERO_WIDTH.contains(&c)));
    }

    #[test]
    fn fingerprint_is_dropped() {
        assert_eq!(
            strip_fingerprint(Some("vllm-0.34.0rc1.dev302+gbe47189f3-dp4-ep-fd0d5c40")),
            None
        );
    }
}
