use serde_json::{json, Value};

use crate::types::chat::ChatCompletionRequest;

pub struct BrnaMapper;

impl BrnaMapper {
    /// Build the OpenAI-compatible request body for Baruna Dev.
    pub fn build_body(&self, request: &ChatCompletionRequest, stream: bool) -> Value {
        let model_name = request
            .model
            .strip_prefix("brna/")
            .unwrap_or(&request.model);
        let mut body = json!({
            "model": model_name,
            "messages": request.messages.iter().filter_map(|m| serde_json::to_value(m).ok()).collect::<Vec<_>>(),
            "stream": stream,
            "max_tokens": request.max_tokens.unwrap_or(2048),
        });
        if let Some(v) = request.temperature {
            body["temperature"] = json!(v);
        }
        if let Some(v) = request.top_p {
            body["top_p"] = json!(v);
        }
        if let Some(ref v) = request.tools {
            body["tools"] = serde_json::to_value(v).unwrap_or_default();
        }
        if let Some(ref v) = request.tool_choice {
            body["tool_choice"] = v.clone();
        }
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        } else if let Some(ref v) = request.stream_options {
            body["stream_options"] = v.clone();
        }
        body
    }
}

#[cfg(test)]
mod vision_passthrough_tests {
    use super::*;
    use serde_json::json;

    /// Representative `to_value(message)` provider: multimodal content arrays
    /// must reach the upstream body verbatim.
    #[test]
    fn parts_forwarded_as_openai_content_array() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "brna/test-model",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "text", "text": "what color"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "auto"}}
                ]}
            ]
        }))
        .unwrap();
        let body = BrnaMapper.build_body(&req, false);
        assert_eq!(body["messages"][0]["content"], json!("be brief"));
        assert_eq!(
            body["messages"][1]["content"],
            json!([
                {"type": "text", "text": "what color"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "auto"}}
            ])
        );
    }

    #[test]
    fn text_only_messages_stay_plain_strings() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "brna/test-model",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let body = BrnaMapper.build_body(&req, false);
        assert_eq!(body["messages"][0]["content"], json!("hello"));
    }
}
