// Provider freeze — a per-provider "pause all keys" switch.
//
// Stored as a row in `provider_flags` (flag = 'frozen'), toggled from the admin
// UI. When enabled, every request routed to that provider fails fast with 503
// `no_available_keys` BEFORE a key is picked.
//
// Why a flag instead of deactivating keys: a provider can hold thousands of
// keys, and the key admin UI caps bulk-select at 50, so pausing a provider
// key-by-key is impractical. One flag flips the whole pool at once and is
// reversible without touching key state.
//
// Per-provider toggle via admin API: POST /admin/api/providers/:id/flags
// Default: OFF for all providers.

use crate::error::GatewayError;
use sqlx::PgPool;

/// Check if a provider has the frozen flag enabled.
pub async fn is_frozen(db: &PgPool, provider_id: &str) -> bool {
    let result: Option<bool> = sqlx::query_scalar(
        "SELECT enabled FROM provider_flags WHERE provider_id = $1 AND flag = 'frozen'",
    )
    .bind(provider_id)
    .fetch_optional(db)
    .await
    .ok()
    .flatten();
    result.unwrap_or(false)
}

/// Fail with 503 `no_available_keys` when the provider is frozen.
///
/// Call this right before dispatching to a provider so every entry point
/// (direct model call, combo tier, streaming) honours the switch.
pub async fn ensure_not_frozen(db: &PgPool, provider_id: &str) -> Result<(), GatewayError> {
    if !is_frozen(db, provider_id).await {
        return Ok(());
    }
    tracing::warn!(
        "PROVIDER FROZEN: {} — returning 503 no_available_keys",
        provider_id
    );
    Err(GatewayError::NoAvailableKeys(format!(
        "Provider '{}' is frozen — all keys paused by operator",
        provider_id
    )))
}
