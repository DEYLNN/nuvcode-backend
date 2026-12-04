use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrnaCredential {
    pub api_key: String,
}

impl BrnaCredential {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Empty credential".into());
        }
        Ok(BrnaCredential {
            api_key: trimmed.to_string(),
        })
    }
}
