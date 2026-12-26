use serde_json::{json, Value};

use crate::types::chat::ChatCompletionRequest;

use super::constants;

/// Translate OpenAI Chat Completions request → OpenAI Responses API request.
///
/// Differences:
/// - `messages` becomes `input` (array of message items).
/// - `system`/`developer` become `instructions` (joined by blank line).
/// - `stream: true` is forced (Codex Responses API streams).
/// - Model id is mapped from `cx/<frontend>` → backend id from MODELS table.
pub struct CxMapper;

impl CxMapper {
    pub fn to_responses_request(&self, request: ChatCompletionRequest) -> Value {
        let model_id = request.model.trim_start_matches("cx/");
        let backend_model = constants::MODELS
            .iter()
            .find(|m| m.id == model_id)
            .map(|m| m.backend_model)
            .unwrap_or(model_id);

        let mut instructions = Vec::new();
        let mut input: Vec<Value> = Vec::new();

        for msg in request.messages {
            let role = msg.role.as_str();
            let content = msg
                .content
                .as_ref()
                .map(|c| c.text_lossy())
                .unwrap_or_default();

            if role == "system" || role == "developer" {
                if !content.is_empty() {
                    instructions.push(content);
                }
                continue;
            }

            // Preserve `assistant` role + use `output_text` (output direction).
            // User/system/developer → `input_text` (input direction).
            let (mapped_role, content_type) = if role == "assistant" {
                ("assistant", "output_text")
            } else {
                ("user", "input_text")
            };
            // Multimodal user message → Responses API content items. Responses
            // API `input_image.image_url` is a plain string (unlike Chat
            // Completions' `{url, detail}` object).
            let items: Vec<Value> = match msg.content.as_ref() {
                Some(crate::types::chat::MessageContent::Parts(parts))
                    if role != "assistant" && parts.iter().any(|p| p.is_image()) =>
                {
                    parts
                        .iter()
                        .filter_map(|p| match p.kind() {
                            "text" => p.text().map(|t| json!({ "type": content_type, "text": t })),
                            "image_url" => p
                                .image_url()
                                .map(|u| json!({ "type": "input_image", "image_url": u })),
                            _ => None,
                        })
                        .collect()
                }
                _ => vec![json!({ "type": content_type, "text": content })],
            };
            input.push(json!({
                "type": "message",
                "role": mapped_role,
                "content": items,
            }));
        }

        if input.is_empty() {
            input.push(json!({
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "..." }]
            }));
        }

        let mut body = json!({
            "model": backend_model,
            "input": input,
            "stream": true,
            "store": false,
            "reasoning": {
                "effort": request.reasoning_effort.as_deref().unwrap_or(constants::DEFAULT_REASONING_EFFORT),
                "summary": "auto",
            },
        });

        if !instructions.is_empty() {
            body["instructions"] = json!(instructions.join("\n\n"));
        }

        // Include reasoning encrypted content — required by the Codex backend
        // for reasoning models; without it no reasoning events are emitted.
        if body["reasoning"]["effort"].as_str() != Some("none") {
            body["include"] = json!(["reasoning.encrypted_content"]);
        }

        // Codex Responses API rejects these params — drop them (mirrors 9router).
        // max_output_tokens is the offending one (400 "Unsupported parameter").
        // temperature/top_p are also unsupported on this endpoint.

        // Forward tools — Codex Responses API uses FLAT shape:
        //   { type: "function", name, description, parameters }
        // (Chat Completions wraps in { function: { name, … } }). Codex backend
        // returns 422 "missing field `name`" without the reshape.
        if let Some(tools) = request.tools.as_ref() {
            let flat: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "name": t.function.name,
                        "description": t.function.description.clone().unwrap_or_default(),
                        "parameters": t.function.parameters.clone().unwrap_or_else(|| {
                            json!({ "type": "object", "properties": {} })
                        }),
                    })
                })
                .collect();
            if !flat.is_empty() {
                body["tools"] = Value::Array(flat);
            }
        }
        if let Some(tc) = request.tool_choice.as_ref() {
            body["tool_choice"] = tc.clone();
        }

        body
    }
}

#[cfg(test)]
mod vision_tests {
    use super::*;
    use serde_json::json;

    fn req(content: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "cx/gpt-5",
            "messages": [
                {"role": "system", "content": "be nice"},
                {"role": "user", "content": content}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn user_parts_emit_input_text_and_input_image() {
        let body = CxMapper.to_responses_request(req(json!([
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ])));
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 1);
        assert_eq!(
            input[0]["content"],
            json!([
                {"type": "input_text", "text": "what is this"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ])
        );
        assert_eq!(body["instructions"], json!("be nice"));
    }

    #[test]
    fn text_only_user_content_is_unchanged() {
        let body = CxMapper.to_responses_request(req(json!("hello")));
        assert_eq!(
            body["input"][0]["content"],
            json!([{"type": "input_text", "text": "hello"}])
        );
    }
}
