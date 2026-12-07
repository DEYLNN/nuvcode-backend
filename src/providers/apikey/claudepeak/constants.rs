pub const PROVIDER_ID: &str = "clp";
pub const PROVIDER_NAME: &str = "ClaudePeak";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#8B5CF6";
/// Icon: purple badge asset in `frontend/public/providers/claudepeak.png`.
pub const ICON_NAME: &str = "claudepeak.png";
pub const BASE_URL: &str = "https://api.claudepeak.com/v1";
pub const VALIDATE_URL: &str = "https://api.claudepeak.com/v1/models";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
/// ClaudePeak answers a bare `python-urllib/x.y` User-Agent with 403, so pin a
/// non-bot UA on every request.
pub const USER_AGENT: &str = "nuvcode/1.0";

/// Per-key requests-per-minute cap, from `NUV_CLP_RPM` (default 45).
/// `NUV_CLP_RPM=0` disables.
pub fn clp_rpm() -> u32 {
    std::env::var("NUV_CLP_RPM")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(45)
}

/// Per-key cap on *simultaneous* in-flight requests, from `NUV_CLP_CONCURRENCY`
/// (default 4). `NUV_CLP_CONCURRENCY=0` disables.
pub fn clp_concurrency() -> usize {
    std::env::var("NUV_CLP_CONCURRENCY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(4)
}

/// Retries after an upstream 429 whose body says `capacity_exhausted`,
/// from `NUV_CLP_429_RETRIES` (default 3).
pub fn clp_429_retries() -> u32 {
    std::env::var("NUV_CLP_429_RETRIES")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(3)
}

/// Base backoff before retrying a `capacity_exhausted` 429, in ms
/// (default 1500). Doubles per retry with jitter.
pub fn clp_429_backoff_ms() -> u64 {
    std::env::var("NUV_CLP_429_BACKOFF_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1500)
}

/// Ceiling for the retry backoff, from `NUV_CLP_429_BACKOFF_MAX_MS` (default 10000).
pub fn clp_429_backoff_max_ms() -> u64 {
    std::env::var("NUV_CLP_429_BACKOFF_MAX_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(10_000)
}

/// Seconds a request may wait for a free concurrency slot before giving up,
/// from `NUV_CLP_BUSY_WAIT_SECS` (default 20). Requests queue here instead of
/// being refused.
pub fn clp_busy_wait_secs() -> u64 {
    std::env::var("NUV_CLP_BUSY_WAIT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(20)
}

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

/// Seed catalogue — the live list comes from `/v1/models`.
pub const MODELS: &[ModelDef] = &[
    ModelDef { id: "ernie-5.5-flash", context_length: 131072 },
    ModelDef { id: "particle-1", context_length: 200000 },
    ModelDef { id: "qwen4-max", context_length: 1048576 },
    ModelDef { id: "subq-savant", context_length: 1000000 },
    ModelDef { id: "glm-5.3", context_length: 524288 },
    ModelDef { id: "deepseek-v4.1-flash", context_length: 1048576 },
    ModelDef { id: "nemotron-3.5-super-vl", context_length: 262144 },
    ModelDef { id: "glm-5.3-flash", context_length: 524288 },
    ModelDef { id: "zai-glm-5-3-flash", context_length: 524288 },
    ModelDef { id: "nemotron-3.5-lightning", context_length: 262144 },
    ModelDef { id: "deepseek-v4.1-flash-1017-swift", context_length: 1048576 },
    ModelDef { id: "exaone-2.5", context_length: 262144 },
    ModelDef { id: "qwen3.8-max", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-1017-hehe", context_length: 1048576 },
    ModelDef { id: "deepseek-v4-1-flash", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-1017-hore", context_length: 1048576 },
    ModelDef { id: "qwen3.8-flash", context_length: 1048576 },
    ModelDef { id: "nemotron-3-ultra", context_length: 262144 },
    ModelDef { id: "hy3", context_length: 200000 },
    ModelDef { id: "minimax-m3.1-flash", context_length: 200000 },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "claudepeak",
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
