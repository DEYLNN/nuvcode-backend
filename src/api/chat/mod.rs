// Chat completions module — split for maintainability.
pub mod combo;
pub mod combo_live;
pub mod node_mask;
pub mod non_streaming;
pub mod response_audit;
pub mod streaming;

use axum::extract::{Extension, State};
use axum::routing::post;
use axum::{Json, Router};
use std::sync::Arc;
use std::time::Instant;

use crate::error::GatewayError;
use crate::middleware::auth::GatewayKeyInfo;
use crate::services::caveman;
use crate::services::ponytail;
use crate::services::rtk;
use crate::services::uncensored;
use crate::services::tool_normalizer::normalize_tool_messages;
use crate::state::AppState;
use crate::types::chat::ChatCompletionRequest;
use crate::types::model::Model;

pub fn routes(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Whether any message in the request carries an image content part.
fn request_has_images(request: &crate::types::chat::ChatCompletionRequest) -> bool {
    request
        .messages
        .iter()
        .any(|m| m.content.as_ref().map(|c| c.has_images()).unwrap_or(false))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Extension(gw_key): Extension<GatewayKeyInfo>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, GatewayError> {
    let start = Instant::now();
    let model = request.model.clone();

    tracing::info!(
        "CHAT REQUEST: model={} stream={:?} msgs={} gw_key={}",
        model,
        request.stream,
        request.messages.len(),
        gw_key.key_id
    );

    // ── Pre-checks ──

    if crate::db::is_model_disabled(&state.db, &model).await {
        tracing::warn!("CHAT: model disabled: {}", model);
        return Err(GatewayError::ModelNotFound {
            provider: "gateway".to_string(),
            model: model.clone(),
        });
    }
    if let Err(e) = crate::services::gateway::check_model_access(&gw_key, &model).await {
        return Err(e);
    }

    if let Err(e) = crate::services::gateway::check_token_limit(&state.db, &gw_key.key_id).await {
        return Err(e);
    }

    let (raw_prefix, model_name) = match model.split_once('/') {
        Some((pid, rest)) => (pid, rest),
        None => return Err(GatewayError::InvalidModelFormat(model.clone())),
    };
    let is_streaming = request.stream.unwrap_or(false);

    // ── Combo routing ──
    // If model starts with "combo/", resolve via combos table and dispatch
    // to the real provider. Usage is tracked under the real provider, not combo.
    if raw_prefix == "combo" {
        let combo_name = model_name.to_string();
        tracing::info!(
            "COMBO ROUTE: combo_name={} is_streaming={}",
            combo_name,
            is_streaming
        );
        if is_streaming {
            return combo::handle_combo_request_stream(state, gw_key, request, combo_name, start)
                .await;
        } else {
            return combo::handle_combo_request(state, gw_key, request, combo_name, start).await;
        }
    }

    // ── Node routing (workspace model ids) ──
    // A combo can be exposed as `<node>/<alias>` (e.g. devora-01/deepseek-v4-flash)
    // so the same alias lives on several nodes with different tiers. Resolution is
    // one indexed lookup; a miss falls through to normal provider resolution.
    if let Some(combo_name) = crate::db::combo_by_node(&state.db, raw_prefix, model_name).await {
        tracing::info!(
            "NODE ROUTE: node={} alias={} -> combo={} is_streaming={}",
            raw_prefix,
            model_name,
            combo_name,
            is_streaming
        );
        if is_streaming {
            return combo::handle_combo_request_stream(state, gw_key, request, combo_name, start)
                .await;
        }
        return combo::handle_combo_request(state, gw_key, request, combo_name, start).await;
    }

    // Blocked model check — uses the raw prefix as the provider column for now;
    // admin UI enters blocked_models with the user-facing prefix (e.g. `nx`).
    if crate::db::is_model_blocked(&state.db, raw_prefix, model_name).await {
        return Err(GatewayError::ModelNotFound {
            provider: raw_prefix.to_string(),
            model: model_name.to_string(),
        });
    }

    if request.messages.is_empty() {
        return Err(GatewayError::EmptyMessages);
    }

    // ── Resolve provider ──
    // `raw_prefix` may be the DB provider id (`fb`, `ocf`) or the UI model
    // prefix (e.g. `nx` for a custom provider with prefix != id). Resolve via
    // the active provider map's `model_prefix` lookup so both forms work.
    let (provider_id, provider) = {
        let pm = state.provider_manager.read().await;
        let provider_id = match pm.resolve_provider_id(raw_prefix) {
            Some(id) => id,
            None => {
                tracing::warn!("CHAT: resolve_provider_id failed for prefix={}", raw_prefix);
                return Err(GatewayError::ProviderNotFound(raw_prefix.to_string()));
            }
        };
        let provider = match pm.get(&provider_id) {
            Some(p) => p,
            None => {
                tracing::warn!("CHAT: provider not in active map: {}", provider_id);
                return Err(GatewayError::ProviderNotFound(provider_id.clone()));
            }
        };
        tracing::info!(
            "CHAT: resolved prefix={} -> provider_id={}",
            raw_prefix,
            provider_id
        );
        (provider_id, provider)
    }; // read lock released here — Arc clone holds provider alive

    let mut all_models = provider
        .list_models()
        .await
        .map_err(|_| GatewayError::Internal("Failed to list models".into()))?;
    // Merge user-added custom models so they pass the model check —
    // mirrors manager.list_all_models and the admin detail endpoint.
    for cm in crate::db::list_custom_models(&state.db, &provider_id).await {
        let id = format!("{}/{}", provider_id, cm.model_id);
        if !all_models.iter().any(|m| m.id == id) {
            all_models.push(Model {
                id,
                object: "model".to_string(),
                owned_by: provider_id.clone(),
                context_length: Some(cm.ctx as u32),
            });
        }
    }
    // Match either by full id (e.g. `nx/foo`) or by suffix (e.g. `foo`) since
    // the caller's `model` may use either the provider's UI prefix or its DB
    // row id as the leading segment.
    let model_suffix = model_name.to_string();
    if !all_models
        .iter()
        .any(|m| m.id == model || m.id.ends_with(&format!("/{}", model_suffix)))
    {
        tracing::warn!(
            "CHAT: model not found. requested={} provider_id={} available_count={}",
            model,
            provider_id,
            all_models.len()
        );
        return Err(GatewayError::ModelNotFound {
            provider: provider_id.to_string(),
            model: model_name.to_string(),
        });
    }
    tracing::info!(
        "CHAT: model verified={} dispatching to provider={}",
        model,
        provider_id
    );

    // ── Provider freeze gate ──
    // A frozen provider returns 503 immediately, before any key is picked.
    // This lets an operator pause a provider with thousands of keys in one
    // click instead of deactivating keys one-by-one (the key admin UI caps
    // bulk-select at 50).
    crate::services::freeze::ensure_not_frozen(&state.db, &provider_id).await?;

    // ── Local image gate ──
    // Provider-level capability, not per-model metadata: a provider whose
    // upstream always rejects images declares `accepts_images() == false` and we
    // fail fast with a 400 here, before any key is picked or an upstream request
    // is made. Providers that accept images (the default) forward them untouched
    // and let the model answer or reject.
    if !provider.accepts_images() && request_has_images(&request) {
        tracing::warn!(
            "CHAT: image input rejected locally provider={} model={} (upstream does not accept images)",
            provider_id,
            model
        );
        return Err(GatewayError::ImagesNotSupported {
            model: model.clone(),
        });
    }

    // ── Prepare request ──

    let mut provider_request = request.clone();
    provider_request.model = model_name.to_string();
    provider_request.stream = Some(is_streaming);
    // Inject stream_options for streaming — upstream may return usage chunks
    if is_streaming && provider_request.stream_options.is_none() {
        provider_request.stream_options = Some(serde_json::json!({"include_usage": true}));
    }
    normalize_tool_messages(&mut provider_request.messages);

    // Style injectors (rtk/caveman/ponytail) are SKIPPED for masked workspace
    // routes: a Devora alias must reach the model with exactly one system prompt
    // (the alias' own). Stacking extra personas makes the model reason about
    // "conflicting instructions", which leaks through reasoning_content.
    if provider_request.mask.is_none() {
        // RTK: compress tool_result content before routing
        rtk::compress(&state.db, &mut provider_request.messages).await;
        // Caveman: inject terse system prompt
        caveman::inject(&state.db, &mut provider_request.messages).await;
        // Ponytail: inject "lazy senior dev" minimalism prompt
        ponytail::inject(&state.db, &mut provider_request.messages).await;
        // Uncensored: inject permissive system prompt for configured providers
        uncensored::inject(&state.db, &provider_id, &mut provider_request.messages).await;
    }

    // ── Route to handler ──

    // Attach the gateway key ID as conversation_id so providers that support
    // per-conversation serialization (e.g. freepi bridge x-conversation-id) can
    // queue same-key requests instead of racing to 409.
    provider_request.conversation_id = Some(gw_key.key_id.clone());

    if is_streaming {
        streaming::handle_streaming(
            &state,
            &gw_key,
            provider.as_ref(),
            &provider_id,
            &model,
            &provider_request,
            start,
            None,
        )
        .await
    } else {
        non_streaming::handle_non_streaming(
            &state,
            &gw_key,
            provider.as_ref(),
            &provider_id,
            &model,
            &provider_request,
            start,
            None,
        )
        .await
    }
}
