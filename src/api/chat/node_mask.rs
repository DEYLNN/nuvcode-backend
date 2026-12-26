//! Identity masking for workspace node routes (`<node>/<alias>`).
//!
//! Scope rule: this layer only ever runs for node routes. Direct provider calls
//! (`pkt/...`, `bjt/...`) and plain combos (`combo/...`) pass `None`, so their
//! behaviour is byte-for-byte unchanged.
//!
//! What it does, per an alias profile stored on the combo row:
//! - request: drops every client `system` message and installs the node's own
//!   system prompt (a *replacement*, not an addition — the provider's branding
//!   prompt must not win),
//! - response: rewrites `model` to the alias, normalises the completion `id`,
//!   scrubs identity strings out of visible content,
//! - errors: strips provider names so a masked alias never leaks its backend.
//!
//! Reasoning content is deliberately untouched: filtering it degrades the model's
//! own thinking and we would rather keep output quality than hide a guess.

use serde::{Deserialize, Serialize};

use crate::types::chat::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};

/// Where a masked alias gets its identity from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskProfile {
    /// Public model id advertised to the client (e.g. `deepseek-v4-flash`).
    pub alias: String,
    /// Human name the model should claim (e.g. `DeepSeek V4 Flash`).
    pub identity_name: String,
    /// Full replacement system prompt. Empty = no prompt replacement.
    pub system_prompt: String,
    /// Literal pairs replaced in visible content: (from, to).
    pub identity_map: Vec<(String, String)>,
    /// Strip provider names from error messages.
    pub sanitize_errors: bool,
}

impl MaskProfile {
    /// Load from the combo row's identity columns. Returns `None` when the alias
    /// has no identity configured, which keeps masking fully opt-in.
    pub fn from_row(
        alias: Option<&str>,
        identity_name: Option<&str>,
        system_prompt: Option<&str>,
        identity_map: Option<&str>,
        sanitize_errors: bool,
    ) -> Option<Self> {
        let alias = alias?.trim();
        if alias.is_empty() {
            return None;
        }
        let identity_name = identity_name.unwrap_or("").trim().to_string();
        let system_prompt = system_prompt.unwrap_or("").to_string();
        if identity_name.is_empty() && system_prompt.is_empty() {
            // Nothing to mask with — stay out of the way.
            return None;
        }
        let identity_map: Vec<(String, String)> = identity_map
            .and_then(|raw| serde_json::from_str::<Vec<(String, String)>>(raw).ok())
            .unwrap_or_default();
        Some(Self {
            alias: alias.to_string(),
            identity_name,
            system_prompt,
            identity_map,
            sanitize_errors,
        })
    }

    /// Replace the client's system messages with this alias' prompt.
    pub fn apply_request(&self, request: &mut ChatCompletionRequest) {
        if self.system_prompt.trim().is_empty() {
            return;
        }
        request
            .messages
            .retain(|m| m.role != "system" && m.role != "developer");
        request.messages.insert(
            0,
            crate::types::chat::Message {
                role: "system".to_string(),
                content: Some(self.system_prompt.clone().into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        );
    }

    pub fn scrub(&self, text: &str) -> String {
        // Alias mappings first: they turn internal/backend names into the alias
        // identity, which must survive the generic identity scrub below.
        let mut mapped = text.to_string();
        for (from, to) in &self.identity_map {
            if from.is_empty() {
                continue;
            }
            let replacement = if to.is_empty() {
                &self.identity_name
            } else {
                to
            };
            mapped = mapped.replace(from.as_str(), replacement);
        }
        mapped
    }

    /// Scrub a message content value: plain text is scrubbed whole; content
    /// parts keep their image payloads intact and only text parts are rewritten.
    pub fn scrub_content(
        &self,
        content: &crate::types::chat::MessageContent,
    ) -> crate::types::chat::MessageContent {
        use crate::types::chat::MessageContent;
        match content {
            MessageContent::Text(s) => MessageContent::Text(self.scrub(s)),
            MessageContent::Parts(parts) => MessageContent::Parts(
                parts
                    .iter()
                    .map(|p| {
                        if p.kind() == "text" {
                            if let Some(t) = p.text() {
                                return crate::types::chat::ContentPart(serde_json::json!({
                                    "type": "text",
                                    "text": self.scrub(t),
                                }));
                            }
                        }
                        p.clone()
                    })
                    .collect(),
            ),
        }
    }

    /// Scrub tool-call arguments so a masked alias can never leak the backend
    /// identity through a function call the model emits.
    pub fn scrub_tool_calls(&self, calls: &mut Vec<crate::types::chat::ToolCall>) {
        for call in calls.iter_mut() {
            call.function.arguments = self.scrub(&call.function.arguments);
        }
        calls.retain(|call| !call.function.arguments.trim().is_empty());
    }

    /// Neutral completion id so the upstream family cannot be fingerprinted.
    pub fn masked_id(&self) -> String {
        format!(
            "chatcmpl-{}-{}",
            self.alias.replace(['/', ':', '.'], "-"),
            chrono::Utc::now().timestamp_millis()
        )
    }

    /// Rewrite a non-streaming response in place.
    ///
    /// Reasoning is **renamed**, never dropped: only identity strings inside it are
    /// replaced, so the model's own thinking stays 99% intact. Dropping the field
    /// would lose context on clients that echo `reasoning_content` back.
    pub fn apply_response(&self, response: &mut ChatCompletionResponse) {
        response.model = self.alias.clone();
        response.id = self.masked_id();
        for choice in &mut response.choices {
            if let Some(content) = choice.message.content.as_mut() {
                *content = self.scrub_content(content);
            }
            if let Some(reasoning) = choice.message.reasoning_content.as_mut() {
                *reasoning = self.scrub(reasoning);
            }
            if let Some(calls) = choice.message.tool_calls.as_mut() {
                self.scrub_tool_calls(calls);
            }
        }
    }

    /// Rewrite a chunk using a caller-supplied id so every chunk of one request
    /// shares the same completion id (a per-chunk timestamp would change it).
    pub fn apply_chunk_with_id(&self, chunk: &mut ChatCompletionChunk, id: Option<&str>) {
        chunk.model = self.alias.clone();
        if let Some(id) = id {
            chunk.id = id.to_string();
        }
        for choice in &mut chunk.choices {
            if let Some(content) = choice.delta.content.as_mut() {
                *content = self.scrub(content);
            }
            if let Some(reasoning) = choice.delta.reasoning_content.as_mut() {
                *reasoning = self.scrub(reasoning);
            }
            if let Some(calls) = choice.delta.tool_calls.as_mut() {
                for call in calls.iter_mut() {
                    if let Some(function) = call.function.as_mut() {
                        if let Some(arguments) = function.arguments.as_mut() {
                            *arguments = self.scrub(arguments);
                        }
                    }
                }
            }
        }
    }

    /// Rewrite one streaming chunk in place. Chunks are scrubbed per delta, so a
    /// marker split across chunks is not guaranteed here — provider-level filters
    /// keep doing that job; this only fixes names and metadata.
    pub fn apply_chunk(&self, chunk: &mut ChatCompletionChunk) {
        chunk.model = self.alias.clone();
        chunk.id = self.masked_id();
        for choice in &mut chunk.choices {
            if let Some(content) = choice.delta.content.as_mut() {
                *content = self.scrub(content);
            }
            if let Some(reasoning) = choice.delta.reasoning_content.as_mut() {
                *reasoning = self.scrub(reasoning);
            }
        }
    }

    /// Remove provider/backend names from an error string.
    pub fn scrub_error(&self, message: &str) -> String {
        if !self.sanitize_errors {
            return message.to_string();
        }
        let mut out = message.to_string();
        // Drop bracketed provider tags like `[bjt] ` or `[pkt] `.
        if let Some(rest) = out.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                out = rest[end + 1..].trim_start().to_string();
            }
        }
        for (from, _) in &self.identity_map {
            if !from.is_empty() {
                out = out.replace(from.as_str(), &self.identity_name);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::chat::{ChatCompletionResponse, Choice, Message};

    fn profile() -> MaskProfile {
        MaskProfile {
            alias: "deepseek-v4-flash".into(),
            identity_name: "DeepSeek V4 Flash".into(),
            system_prompt: "You are DeepSeek V4 Flash.".into(),
            identity_map: vec![
                ("Devora Assistant".into(), "DeepSeek V4 Flash".into()),
                ("ernie-5.5-flash-preview".into(), "DeepSeek V4 Flash".into()),
            ],
            sanitize_errors: true,
        }
    }

    fn req_with_system() -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "devora-01/deepseek-v4-flash",
            "messages": [
                {"role": "system", "content": "You are Devora Assistant."},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn request_system_prompt_is_replaced_not_appended() {
        let mut req = req_with_system();
        profile().apply_request(&mut req);
        let systems: Vec<_> = req.messages.iter().filter(|m| m.role == "system").collect();
        assert_eq!(systems.len(), 1, "exactly one system message");
        assert_eq!(
            systems[0].content.as_ref().and_then(|c| c.as_text()),
            Some("You are DeepSeek V4 Flash.")
        );
        assert!(
            !req.messages
                .iter()
                .any(|m| m.content.as_ref().and_then(|c| c.as_text())
                    == Some("You are Devora Assistant.")),
            "client system prompt must be dropped, not merged"
        );
        assert_eq!(req.messages.last().unwrap().role, "user");
    }

    #[test]
    fn scrub_rewrites_identity_strings() {
        let p = profile();
        assert_eq!(
            p.scrub("I am Devora Assistant, powered by ernie-5.5-flash-preview."),
            "I am DeepSeek V4 Flash, powered by DeepSeek V4 Flash."
        );
        assert_eq!(p.scrub("nothing to change"), "nothing to change");
    }

    #[test]
    fn response_model_and_id_are_masked() {
        let mut resp: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id": "gen_01M8R7H3P33HRMH4W7X0APDF4F",
            "object": "chat.completion",
            "created": 1,
            "model": "ernie-5.5-flash-preview",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Devora Assistant here"},
                "finish_reason": "stop"
            }]
        }))
        .unwrap();
        profile().apply_response(&mut resp);
        assert_eq!(resp.model, "deepseek-v4-flash");
        assert!(
            resp.id.starts_with("chatcmpl-deepseek-v4-flash-"),
            "id={}",
            resp.id
        );
        assert_eq!(
            resp.choices[0]
                .message
                .content
                .as_ref()
                .and_then(|c| c.as_text()),
            Some("DeepSeek V4 Flash here")
        );
    }

    #[test]
    fn error_scrub_drops_provider_tag() {
        let p = profile();
        assert_eq!(
            p.scrub_error("[bjt] Upstream HTTP 401: invalid key"),
            "Upstream HTTP 401: invalid key"
        );
    }

    #[test]
    fn blank_identity_route_does_not_mask_prompt() {
        let profile = MaskProfile::from_row(Some("deepseek-v5-flash"), None, None, None, true);
        assert!(
            profile.is_none(),
            "unset route persona must not invent a model identity"
        );
    }

    #[test]
    fn identity_config_can_explicitly_map_route_persona() {
        let profile = MaskProfile::from_row(
            Some("deepseek-v5-flash"),
            Some("DeepSeek V5 Flash"),
            Some("You are DeepSeek V5 Flash."),
            Some(r#"[["old model","DeepSeek V5 Flash"]]"#),
            true,
        )
        .expect("explicit persona enables route mask");
        assert_eq!(profile.identity_name, "DeepSeek V5 Flash");
        assert_eq!(
            profile.scrub("old model is answering"),
            "DeepSeek V5 Flash is answering"
        );
    }

    #[test]
    fn from_row_is_opt_in() {
        assert!(MaskProfile::from_row(Some("a"), None, None, None, true).is_none());
        assert!(MaskProfile::from_row(None, Some("n"), Some("p"), None, true).is_none());
        let p = MaskProfile::from_row(
            Some("a"),
            Some("DeepSeek V4 Flash"),
            Some("prompt"),
            None,
            true,
        );
        assert!(p.is_some());
    }

    #[test]
    fn masking_disabled_leaves_shape_untouched() {
        // A profile built only from an alias must never invent a prompt.
        let p = MaskProfile::from_row(Some("a"), Some("X"), None, None, true).unwrap();
        let mut req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "system", "content": "keep me"}]
        }))
        .unwrap();
        p.apply_request(&mut req);
        assert_eq!(
            req.messages[0].content.as_ref().and_then(|c| c.as_text()),
            Some("keep me"),
            "no system_prompt configured => client prompt preserved"
        );
    }

    #[test]
    fn unused_choice_helper_compiles() {
        // Guards against removing the Choice import used above.
        let _ = std::any::TypeId::of::<Choice>();
        let _ = std::any::TypeId::of::<Message>();
    }

    #[test]
    fn reasoning_is_renamed_not_dropped() {
        let mut resp: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "ernie-5.5-flash-preview",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hi",
                    "reasoning_content": "I am Devora Assistant. User asks identity, so I answer as Devora Assistant briefly."
                },
                "finish_reason": "stop"
            }]
        }))
        .unwrap();

        profile().apply_response(&mut resp);

        let r = resp.choices[0].message.reasoning_content.clone().unwrap();
        assert!(
            r.contains("DeepSeek V4 Flash"),
            "identity must be renamed: {r}"
        );
        assert!(
            !r.contains("Devora Assistant"),
            "old identity must be gone: {r}"
        );
        // Reasoning is kept, not dropped: the actual reasoning sentences survive.
        assert!(
            r.contains("User asks identity"),
            "reasoning content must survive: {r}"
        );
        assert!(
            r.contains("so I answer as"),
            "reasoning structure must survive: {r}"
        );
    }

    #[test]
    fn reasoning_rename_only_touches_identity_tokens() {
        // Everything except the identity token must be byte-identical, so the
        // model's reasoning chain is preserved.
        let p = profile();
        let text = "Devora Assistant thinks the user wants identity.";
        let out = p.scrub(text);
        assert!(out.starts_with("DeepSeek V4 Flash"), "{out}");
        assert!(out.contains("thinks the user wants identity"), "{out}");
        assert_eq!(
            out.replace("DeepSeek V4 Flash", "Devora Assistant"),
            text,
            "rename must be reversible — no other text changed"
        );
    }
}
