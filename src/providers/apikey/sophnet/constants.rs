pub const PROVIDER_ID: &str = "sop";
pub const PROVIDER_NAME: &str = "Sophnet";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#10B981";
pub const ICON_NAME: &str = "sop.png";
pub const BASE_URL: &str = "https://www.sophnet.com/api/open-apis";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

/// Per-key requests-per-minute cap for sop, read from `NUV_SOP_RPM` (default
/// 10). Sophnet rate-limits on requests/min (TPM unknown), so a local cap keeps
/// individual keys under the limit and lets the pool fail over instead of all
/// keys getting 429'd at once. Set `NUV_SOP_RPM=0` to disable.
pub fn sop_rpm() -> u32 {
    std::env::var("NUV_SOP_RPM")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(10)
}

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[
    ModelDef {
        id: "GLM-5.2",
        context_length: 1000000,
    },
    ModelDef {
        id: "DeepSeek-V4-Pro",
        context_length: 1000000,
    },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "sophnet",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://www.sophnet.com/api/open-apis/v1/models",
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
