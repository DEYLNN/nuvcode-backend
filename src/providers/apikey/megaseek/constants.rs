pub const PROVIDER_ID: &str = "ms";
pub const PROVIDER_NAME: &str = "Megaseek";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#F59E0B";
pub const ICON_NAME: &str = "megaseek.png";
pub const BASE_URL: &str = "https://api.megaseek.dev";
pub const VALIDATE_URL: &str = "https://api.megaseek.dev/v1/models";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

/// Per-key requests-per-minute cap for Megaseek, from `NUV_MS_RPM` (default 10).
/// The upstream returns 429 "Requests per minute limit reached" past its own
/// budget, so a local cap keeps each key under it and lets the pool fail over.
/// `NUV_MS_RPM=0` disables.
pub fn ms_rpm() -> u32 {
    std::env::var("NUV_MS_RPM")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(10)
}

/// Per-key max concurrent in-flight requests, from `NUV_MS_CONCURRENCY`
/// (default 3). Megaseek caps each account at ~3 in-flight; a 4th gets 429.
/// `NUV_MS_CONCURRENCY=0` disables the cap.
pub fn ms_concurrency() -> usize {
    std::env::var("NUV_MS_CONCURRENCY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(3)
}

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[ModelDef {
    id: "deepseek-v4.1-flash",
    context_length: 200000,
}];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "megaseek",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: VALIDATE_URL,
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
