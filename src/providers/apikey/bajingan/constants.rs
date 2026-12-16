pub const PROVIDER_ID: &str = "bjt";
pub const PROVIDER_NAME: &str = "Bajingan Tech";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#FF3D81";
pub const ICON_NAME: &str = "bjt.png";
pub const BASE_URL: &str = "https://api.bajingan.tech";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[
    // DeepSeek V4 / V4.1 family (all 1M ctx, upstream 2026-12-16)
    ModelDef { id: "DeepSeek-V4-Flash-0731", context_length: 1048576 },
    ModelDef { id: "DeepSeek-V4-Flash-0731-UNCENSORED", context_length: 1048576 },
    ModelDef { id: "DeepSeek-V4.1-Flash", context_length: 1048576 },
    ModelDef { id: "DeepSeek-V4.1-Flash-1017-UNCENSORED", context_length: 1048576 },
    ModelDef { id: "DeepSeek-v4.1-flash-1214", context_length: 1048576 },
    // GLM 5.3 Flash (1M ctx)
    ModelDef { id: "GLM-5.3-Flash", context_length: 1000000 },
    ModelDef { id: "GLM-5.3-Flash-UNCENSORED", context_length: 1000000 },
    // Quality 1M models already seeded
    ModelDef { id: "Claude-Haiku-5.5", context_length: 1000000 },
    ModelDef { id: "ernie-5.5-flash-preview", context_length: 1024000 },
    ModelDef { id: "ernie-5.5-flash-preview-UNCENSORED", context_length: 1024000 },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "bajingan",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://api.bajingan.tech/v1/models",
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
