pub const PROVIDER_ID: &str = "subq";
pub const PROVIDER_NAME: &str = "Subquadratic";
pub const CATEGORY: &str = "apikey";
pub const COLOR: &str = "#06B6D4";
pub const ICON_NAME: &str = "subq.png";
pub const BASE_URL: &str = "https://api.subq.ai/v1";
pub const VALIDATE_URL: &str = "https://api.subq.ai/v1/models";
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const STREAM_FIRST_CHUNK_TIMEOUT_SECS: u64 = 200;
pub const STREAM_STALL_TIMEOUT_SECS: u64 = 360;
pub const USER_AGENT: &str = "nuvcode/1.0";

#[derive(Debug, Clone)]
pub struct ModelDef {
    pub id: &'static str,
    pub context_length: u32,
}

pub const MODELS: &[ModelDef] = &[ModelDef {
    id: "subq-savant-1.4",
    context_length: 4000000,
}];

pub fn provider_spec() -> crate::providers::spec::ProviderSpec {
    crate::providers::spec::ProviderSpec {
        id: PROVIDER_ID,
        name: PROVIDER_NAME,
        full_name: "subquadratic",
        category: CATEGORY,
        base_url: BASE_URL,
        validate_url: VALIDATE_URL,
        compatible_api: "openai-responses",
        supports_streaming: true,
        supports_tools: true,
        supports_vision: true,
        color: COLOR,
        icon_name: ICON_NAME,
        usage_url: None,
        quirks: Default::default(),
    }
}
