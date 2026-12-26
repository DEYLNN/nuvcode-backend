pub const PROVIDER_ID: &str = "brna";
pub const PROVIDER_NAME: &str = "Baruna Dev";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#111827";
pub const ICON_NAME: &str = "brna.png";
pub const BASE_URL: &str = "https://baruna.dev/v1";
pub const DEFAULT_TIMEOUT_SECS: u64 = 64;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 120;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 120;
pub const USER_AGENT: &str = "nuvcode/1.0";

/// Per-key requests-per-minute cap, from `NUV_BRNA_RPM` (default 45).
/// `NUV_BRNA_RPM=0` disables the cap.
pub fn brna_rpm() -> u32 {
    parse_rpm(std::env::var("NUV_BRNA_RPM").ok().as_deref())
}

/// Pure parser used so tests can verify the default without depending on the
/// process environment (which may carry `NUV_BRNA_RPM` at runtime).
pub fn parse_rpm(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(45)
}

/// Per-key simultaneous in-flight cap, from `NUV_BRNA_CONCURRENCY` (default 3).
/// `NUV_BRNA_CONCURRENCY=0` disables the cap.
pub fn brna_concurrency() -> usize {
    parse_concurrency(std::env::var("NUV_BRNA_CONCURRENCY").ok().as_deref())
}

/// Pure parser so tests can assert the default without depending on the
/// process environment (deployments override the cap via `.env`).
pub fn parse_concurrency(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(3)
}

/// Maximum time a request waits for a concurrency slot before failing.
/// `NUV_BRNA_BUSY_WAIT_SECS` defaults to 20 seconds.
pub fn brna_busy_wait_secs() -> u64 {
    std::env::var("NUV_BRNA_BUSY_WAIT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(20)
}

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[ModelDef {
    id: "deepseek-v4.1-flash-1214",
    context_length: 1048576,
}];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "Baruna Dev",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://baruna.dev/v1/models",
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
