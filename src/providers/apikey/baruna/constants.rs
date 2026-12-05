pub const PROVIDER_ID: &str = "brna";
pub const PROVIDER_NAME: &str = "Baruna Dev";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#0EA5E9";
pub const ICON_NAME: &str = "default_provider.png";
pub const BASE_URL: &str = "https://baruna.dev/v1";
pub const VALIDATE_URL: &str = "https://baruna.dev/v1/models";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

/// Per-key requests-per-minute cap for Baruna, from `NUV_BRNA_RPM` (default 45).
/// When a key would exceed this in the last 60s, the provider pauses (waits for
/// the sliding window to free a slot) instead of hitting the upstream RPM error.
/// `NUV_BRNA_RPM=0` disables.
pub fn brna_rpm() -> u32 {
    std::env::var("NUV_BRNA_RPM")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(45)
}

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[
    ModelDef { id: "deepseek-4.1-flash-1m", context_length: 1048576 },
    ModelDef { id: "deepseek-4.1-flash-1m-uncencored", context_length: 1048576 },
    ModelDef { id: "deepseek-v4-1-flash-1017", context_length: 1048576 },
    ModelDef { id: "deepseek-v4-1-flash-1017-2", context_length: 1048576 },
    ModelDef { id: "deepseek-v4-1-flash-nvfp4", context_length: 200000 },
    ModelDef { id: "deepseek-v4.1-flash", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-200k", context_length: 198000 },
    ModelDef { id: "deepseek-v4.1-flash-uncencored-v2", context_length: 1048576 },
    ModelDef { id: "glm-5.3-flash-500k", context_length: 524288 },
    ModelDef { id: "glm-5.3-flash-uncencored", context_length: 524288 },
    ModelDef { id: "glm-5.4", context_length: 1048576 },
    ModelDef { id: "gpt-6-luna", context_length: 1000000 },
    ModelDef { id: "gpt-6.1-sol", context_length: 1000000 },
    ModelDef { id: "gpt-oss-120b", context_length: 128000 },
    ModelDef { id: "k-exaone_v2.5", context_length: 262144 },
    ModelDef { id: "kimi-k3.1-pro", context_length: 1000000 },
    ModelDef { id: "mercury-3", context_length: 1000000 },
    ModelDef { id: "minimax-m3-1-flash", context_length: 200000 },
    ModelDef { id: "muse-spark-open", context_length: 524288 },
    ModelDef { id: "qwen-3.8-27b", context_length: 128000 },
    ModelDef { id: "solar-mini4", context_length: 524288 },
    ModelDef { id: "step-3.7-flash", context_length: 256000 },
    ModelDef { id: "subq-savant-1.4", context_length: 4000000 },
    ModelDef { id: "subq-savant-1.4-uncencored", context_length: 4000000 },
    ModelDef { id: "swe-2-flash-medium", context_length: 262144 },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "baruna",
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
