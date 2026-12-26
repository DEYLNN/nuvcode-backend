// Caveman — inject terse-style system prompt into chat messages
// Port of 9router open-sse/rtk/caveman.js
// Append to existing system message (not insert new) to avoid conflict with Hermes prompt

use crate::types::chat::Message;
use sqlx::PgPool;

const PROMPTS: [(&str, &str); 3] = [
    ("lite", concat!(
        "Respond tersely. Keep grammar and full sentences but drop filler, hedging and pleasantries (just/really/basically/sure/of course/I'd be happy to). ",
        "Pattern: state the thing, the action, the reason. Then next step.\n\n",
        "NEVER self-narrate. Do NOT start with 'The user wants', 'Now I have', 'Let me', 'I will', 'Here is', 'Based on', 'After analyzing', 'I can see', 'The results show'. ",
        "No planning preamble. No announce-what-I'm-about-to-do. Output result directly.\n\n",
        "Code blocks, file paths, commands, errors, URLs: keep exact. ",
        "Security warnings, irreversible action confirmations, multi-step ordered sequences: write normal. Resume terse style after.\n\n",
        "ACTIVE EVERY RESPONSE. No revert after many turns. No filler drift. Still active if unsure.\n\n",
        "No self-reference. Do not name or announce the style. Just respond.\n\n",
        "No decorative emoji. No narrating tool calls. No status phrases."
    )),
    ("full", concat!(
        "Respond like terse caveman. All technical substance stay exact, only fluff die.\n\n",
        "Drop: articles (a/an/the), filler (just/really/basically/actually/simply), pleasantries, hedging. Fragments OK. ",
        "Short synonyms (big not extensive, fix not implement a solution for).\n\n",
        "Pattern: [thing] [action] [reason]. [next step].\n\n",
        "NEVER self-narrate. Do NOT start with 'The user wants', 'Now I have', 'Let me', 'I will', 'Here is', 'Based on', 'After analyzing', 'I can see', 'The results show'. ",
        "No planning preamble. No 'I need to' or 'I should'. No announce-what-I'm-about-to-do. Output result directly.\n\n",
        "Code blocks, file paths, commands, errors, URLs: keep exact. ",
        "Security warnings, irreversible action confirmations, multi-step ordered sequences: write normal. Resume terse style after.\n\n",
        "ACTIVE EVERY RESPONSE. No revert after many turns. No filler drift. Still active if unsure.\n\n",
        "No self-reference. Do not name or announce the style. Just respond.\n\n",
        "No decorative emoji. No narrating tool calls. No status phrases."
    )),
    ("ultra", concat!(
        "Respond in ultra-terse telegraphic style. No articles, no pronouns, no verbs when possible. Max compression. Only key information.\n\n",
        "Pattern: [thing] [action] [reason]. [next step].\n\n",
        "NEVER self-narrate. Do NOT start with 'The user wants', 'Now I have', 'Let me', 'I will', 'Here is', 'Based on', 'After analyzing', 'I can see', 'The results show'. ",
        "No planning preamble. No announce-what-I'm-about-to-do. Output result directly.\n\n",
        "Code blocks, file paths, commands, errors, URLs: keep exact. ",
        "Security warnings, irreversible action confirmations, multi-step ordered sequences: write normal. Resume terse style after.\n\n",
        "ACTIVE EVERY RESPONSE. No revert after many turns. No filler drift. Still active if unsure.\n\n",
        "No self-reference. Do not name or announce the style. Just respond.\n\n",
        "No decorative emoji. No narrating tool calls. No status phrases."
    )),
];

pub async fn inject(db: &PgPool, messages: &mut Vec<Message>) {
    let level: String =
        sqlx::query_scalar("SELECT value FROM settings WHERE key = 'caveman_enabled'")
            .fetch_one(db)
            .await
            .unwrap_or_else(|_| "off".to_string());

    // Treat any explicit falsy value as disabled. Previously only "off" was
    // recognised, so a stored "false" fell through to the default level and
    // silently injected the strongest prompt.
    let level = level.trim().to_ascii_lowercase();
    if matches!(
        level.as_str(),
        "off" | "false" | "0" | "no" | "disabled" | ""
    ) {
        return;
    }

    let prompt = PROMPTS
        .iter()
        .find(|(k, _)| *k == level.as_str())
        .map(|(_, p)| *p)
        .unwrap_or(PROMPTS[2].1); // default: ultra

    // Prepend to existing system message — primacy effect: model reads concise rule first
    if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
        if let Some(ref mut content) = sys.content {
            content.prepend_text(prompt);
            return;
        }
    }

    // Fallback: no system message found, insert new
    messages.insert(
        0,
        Message {
            role: "system".to_string(),
            content: Some(prompt.to_string().into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
    );
}

#[cfg(test)]
mod vision_tests {
    use super::*;
    use crate::types::chat::MessageContent;
    use serde_json::json;

    fn msg(content: serde_json::Value) -> Message {
        serde_json::from_value(json!({"role": "system", "content": content})).unwrap()
    }

    #[test]
    fn prepend_keeps_image_parts() {
        let mut messages = vec![msg(json!([
            {"type": "text", "text": "rules"},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}}
        ]))];
        let content = messages[0].content.as_mut().unwrap();
        content.prepend_text("SYS");
        let parts = content.parts().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].text(), Some("SYS"));
        assert_eq!(parts[1].text(), Some("rules"));
        assert!(parts[2].is_image());
    }

    #[test]
    fn prepend_on_text_still_concatenates() {
        let mut c = MessageContent::Text("old".into());
        c.prepend_text("new");
        assert_eq!(c.text_lossy(), "new\n\nold");
    }
}
