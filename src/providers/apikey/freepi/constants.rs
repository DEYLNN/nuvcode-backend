pub const PROVIDER_ID: &str = "frp";
pub const PROVIDER_NAME: &str = "freepi";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#3B82F6";
/// Provider icon, served from `/providers/<ICON_NAME>` by the FE.
/// Source asset was a 28×28 favicon; upscaled to 400×400 (matching the other
/// provider icons) with alpha-aware LANCZOS so the transparent edges stay clean.
pub const ICON_NAME: &str = "freepi.png";
/// Host only — the client appends `/v1/chat/completions`, so including `/v1`
/// here would produce `/v1/v1/...`. This differs from the URL pasted by the
/// operator on purpose.
pub const BASE_URL: &str = "https://freepi.getdevora.web.id";
pub const DEFAULT_TIMEOUT_SECS: u64 = 64;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 120;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 120;
pub const USER_AGENT: &str = "nuvcode/1.0";

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

/// Only the two models the operator asked for. `/v1/models` on the upstream
/// lists 31, but the catalogue stays deliberately narrow so no unvetted model
/// becomes reachable through the gateway.
///
/// `deepseek-v4.1-flash` is a **reasoning** model: it spends its budget on
/// `reasoning_content` first, so a small `max_tokens` returns empty `content`
/// with all tokens counted as reasoning (observed: 200 in → 200 reasoning, 0
/// content). Callers need `max_tokens >= ~300` for any visible answer.
pub const MODELS: &[ModelDef] = &[
    ModelDef {
        id: "deepseek-v4.1-flash",
        context_length: 1048576,
    },
    ModelDef {
        id: "glm-5.3-flash",
        context_length: 1_048_576,
    },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "freepi",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://freepi.getdevora.web.id/v1/models",
        compatible_api: "openai-chat",
        supports_streaming: true,
        supports_tools: true,
        supports_vision: false,
        color: COLOR,
        icon_name: ICON_NAME,
        usage_url: None,
        quirks: Default::default(),
    }
}
