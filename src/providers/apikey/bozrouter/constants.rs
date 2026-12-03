pub const PROVIDER_ID: &str = "boz";
pub const PROVIDER_NAME: &str = "BozRouter";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#077BF4";
pub const ICON_NAME: &str = "boz.png";
// BASE_URL carries the /v1 segment because this upstream's API root is /v1.
pub const BASE_URL: &str = "https://api.bozrouter.com/v1";
pub const DEFAULT_TIMEOUT_SECS: u64 = 64;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 120;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 120;
pub const USER_AGENT: &str = "nuvcode/1.0";

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

/// Models exposed by `https://api.bozrouter.com/v1/models`.
///
/// Context windows are the upstream's own `context_window` values, not guesses. The seed entry
/// here is a fallback only: this list is what `list_models()` serves, so a model missing from it
/// is rejected by the gateway with `model_not_found` even though the provider would accept it.
pub const MODELS: &[ModelDef] = &[
    ModelDef { id: "deepseek-v4.1-flash", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-1017", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-uncensored", context_length: 1048576 },
    ModelDef { id: "deepseek-v4.1-flash-nvfp4", context_length: 131072 },
    ModelDef { id: "deepseek/deepseek-v4-flash", context_length: 1000000 },
    ModelDef { id: "gpt-6-luna", context_length: 1050000 },
    ModelDef { id: "sensenova-6.8-flash", context_length: 1000000 },
    ModelDef { id: "exaone-v2.5", context_length: 524288 },
    ModelDef { id: "atria-dawn", context_length: 524288 },
    ModelDef { id: "ernie-5.5-flash-preview", context_length: 131072 },
    ModelDef { id: "mercury-3", context_length: 1000000 },
    ModelDef { id: "minimax-m3.1-flash", context_length: 131072 },
    ModelDef { id: "iceman", context_length: 262144 },
    ModelDef { id: "nemotron-3.5-lightning", context_length: 262144 },
    ModelDef { id: "nemotron-3.5-super-vl", context_length: 131072 },
];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "BozRouter",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: "https://api.bozrouter.com/v1/models",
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
