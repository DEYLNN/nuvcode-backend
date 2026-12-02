pub const PROVIDER_ID: &str = "run";
pub const PROVIDER_NAME: &str = "Runcomputer Cloud";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#111827";
pub const ICON_NAME: &str = "default_provider.png";
// BASE_URL carries no /v1 — client.rs appends "/v1/chat/completions".
pub const BASE_URL: &str = "https://api.runcomputer.cloud";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
// This upstream's reasoning model can spend ~30s before the first token, so the
// stream windows follow packet's generous shape instead of tr's tight 64/120.
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[ModelDef {
    id: "deepseek-v4.1-flash-1017",
    context_length: 1048576,
}];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "Runcomputer Cloud",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://api.runcomputer.cloud/v1/models",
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
