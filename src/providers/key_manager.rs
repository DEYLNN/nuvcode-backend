use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use sqlx::PgPool;

use crate::db::models::ApiKey;
use crate::error::GatewayError;
use crate::services::key_strategy::{strategy_from_config, KeyStrategy, StrategyCtx};

/// Number of consecutive retryable errors before a key is auto-deactivated
/// (set is_active=false). Reset to 0 on mark_success. Admin can re-enable via FE toggle.
pub const AUTO_DEACTIVATE_THRESHOLD: i64 = 3;

/// Runtime state for each key — extends the DB `ApiKey` with in-memory tracking.
#[derive(Debug, Clone)]
pub struct KeyState {
    pub key: ApiKey,
    /// Instant when this key was locked (account-level).
    pub locked_at: Option<Instant>,
    /// Explicit account-level lock expiry.
    pub locked_until: Option<Instant>,
    /// Exponential backoff level (rate-limit only).
    pub backoff_level: u32,
    /// Consecutive sticky-round-robin uses.
    pub consecutive_use_count: i64,
    /// Consecutive retryable errors — auto-deactivate when threshold reached.
    pub consecutive_error_count: i64,
    /// Last time this key was picked.
    pub last_used_at: Option<Instant>,
    /// Per-model lock expiries: (model_id -> expiry Instant).
    pub model_locks: HashMap<String, Instant>,
    /// Reason for the lock (human-readable).
    pub lock_reason: String,
    /// Sliding-window timestamps of recent successful picks, for per-key RPM
    /// throttling. Empty when throttling is disabled (rpm == 0).
    pub recent_picks: std::collections::VecDeque<Instant>,
}

impl KeyState {
    /// Check if account-level lock is active.
    pub fn is_locked(&self, now: Instant) -> bool {
        match self.locked_until {
            Some(expiry) => now < expiry,
            None => false,
        }
    }

    /// Check if a specific model is locked on this key.
    pub fn is_model_locked(&self, model: &str, now: Instant) -> bool {
        self.model_locks
            .get(model)
            .map(|expiry| now < *expiry)
            .unwrap_or(false)
    }
}

/// Lock classification config — mirrors 9router's ERROR_RULES.
pub struct KeyLockConfig {
    /// Auth errors (401/403): fixed cooldown.
    pub auth_cooldown_secs: u64,
    /// Rate limit (429): exponential backoff base (seconds).
    pub rate_limit_backoff_base: u64,
    /// Rate limit: max backoff (seconds).
    pub rate_limit_backoff_max: u64,
    /// Transient errors (5xx): fixed cooldown.
    pub transient_cooldown_secs: u64,
    /// Per-key requests-per-minute cap (sliding 60s window). 0 = disabled.
    /// Local throttle: a key that already served `rpm` requests in the last
    /// minute is skipped (other keys take over) so we stop hammering an upstream
    /// that rate-limits on requests/min (e.g. sophnet).
    pub rpm: u32,
}

impl Default for KeyLockConfig {
    fn default() -> Self {
        Self {
            auth_cooldown_secs: 120,
            rate_limit_backoff_base: 90,
            rate_limit_backoff_max: 300,
            transient_cooldown_secs: 120,
            rpm: 0,
        }
    }
}

/// Sliding window for the per-key RPM cap.
const RPM_WINDOW: Duration = Duration::from_secs(60);

/// Multi-key manager with pluggable selection strategy, account-level lock,
/// per-model lock, exponential backoff, and fallback loop support.
///
/// Provider-agnostic. Each provider instance holds one `KeyManager`.
pub struct KeyManager {
    /// All key states, in provider-defined order (typically priority-sorted).
    states: Mutex<Vec<KeyState>>,
    /// Fallback cursor for non-sticky strategies.
    cursor: AtomicUsize,
    /// Lock cooldown configuration.
    config: KeyLockConfig,
    /// Pluggable key selection strategy.
    strategy: Box<dyn KeyStrategy>,
    /// Provider ID for display.
    provider_id: String,
    /// DB pool for persisting lock state across restarts.
    db_pool: Option<PgPool>,
}

impl KeyManager {
    pub fn new(keys: Vec<ApiKey>, provider_id: &str) -> Self {
        Self::new_with_pool(keys, provider_id, None)
    }

    pub fn new_with_pool(keys: Vec<ApiKey>, provider_id: &str, pool: Option<PgPool>) -> Self {
        let states: Vec<KeyState> = keys
            .into_iter()
            .map(|key| KeyState {
                key,
                locked_at: None,
                locked_until: None,
                backoff_level: 0,
                consecutive_use_count: 0,
                consecutive_error_count: 0,
                last_used_at: None,
                model_locks: HashMap::new(),
                lock_reason: String::new(),
                recent_picks: std::collections::VecDeque::new(),
            })
            .collect();
        Self {
            states: Mutex::new(states),
            cursor: AtomicUsize::new(0),
            config: KeyLockConfig::default(),
            strategy: strategy_from_config("round-robin", 1),
            provider_id: provider_id.to_string(),
            db_pool: pool,
        }
    }

    pub fn with_strategy(mut self, strategy: Box<dyn KeyStrategy>) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_config(mut self, config: KeyLockConfig) -> Self {
        self.config = config;
        self
    }

    /// Set the per-key requests-per-minute cap (sliding 60s window). 0 disables.
    pub fn with_rpm(mut self, rpm: u32) -> Self {
        self.config.rpm = rpm;
        self
    }

    /// Current RPM cap (0 = disabled). Used by providers to decide whether a
    /// `AllKeysRateLimited` error should be retried after a short wait.
    pub fn rpm(&self) -> u32 {
        self.config.rpm
    }

    /// Collect garbage-expired locks (both account and model).
    fn gc(&self, now: Instant) {
        if let Ok(mut states) = self.states.lock() {
            for ks in states.iter_mut() {
                // Account-level lock GC
                if let Some(expiry) = ks.locked_until {
                    if now >= expiry {
                        ks.locked_at = None;
                        ks.locked_until = None;
                        ks.backoff_level = 0;
                        ks.lock_reason.clear();
                    }
                }
                // Model-level lock GC
                ks.model_locks.retain(|_, expiry| now < *expiry);
            }
        }
    }

    /// Pick the next available key using the configured strategy.
    pub fn next(&self) -> Result<ApiKey, GatewayError> {
        self.next_for_model(None)
    }

    /// Pick next key for a specific model (checks model locks).
    pub fn next_for_model(&self, model: Option<&str>) -> Result<ApiKey, GatewayError> {
        self.next_excluding(model, &[])
    }

    /// Pick next key while excluding specific key IDs (for fallback loop).
    pub fn next_excluding(
        &self,
        model: Option<&str>,
        exclude_ids: &[String],
    ) -> Result<ApiKey, GatewayError> {
        let now = Instant::now();
        self.gc(now);

        // RPM cap: an excluded set that also carries keys currently over their
        // per-minute budget, so the strategy skips them and we fail over.
        let mut local_excludes: Vec<String> = exclude_ids.to_vec();
        // Whether any key was skipped specifically for the RPM cap (vs. passed-in
        // excludes), so the terminal error is the right kind.
        let mut rpm_limited = false;
        // Bounded attempts so a full pool of rate-limited keys exits instead of
        // looping forever.
        let max_tries = self.total_count().max(1) * 2;
        for _ in 0..max_tries {
            let selected_id = {
                let states = self.states.lock().unwrap_or_else(|p| p.into_inner());
                let ctx = StrategyCtx {
                    keys: &states,
                    exclude_ids: &local_excludes,
                    model,
                    now,
                };
                self.strategy.select(&ctx).map(|ks| ks.key.id.clone())
            };

            let Some(selected_id) = selected_id else {
                return Err(if rpm_limited {
                    GatewayError::AllKeysRateLimited(
                        "All keys hit their per-minute request cap".into(),
                    )
                } else {
                    GatewayError::NoAvailableKeys("All keys locked or unavailable".into())
                });
            };

            let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
            let selected = match states.iter_mut().find(|ks| ks.key.id == selected_id) {
                Some(ks) => ks,
                None => {
                    return Err(GatewayError::NoAvailableKeys(
                        "Selected key disappeared".into(),
                    ))
                }
            };

            // Enforce the per-key RPM window when configured.
            if self.config.rpm > 0 {
                selected
                    .recent_picks
                    .retain(|t| now.duration_since(*t) < RPM_WINDOW);
                if selected.recent_picks.len() as u32 >= self.config.rpm {
                    let over_id = selected.key.id.clone();
                    rpm_limited = true;
                    drop(states);
                    local_excludes.push(over_id);
                    continue;
                }
                selected.recent_picks.push_back(now);
            }

            selected.last_used_at = Some(now);
            selected.consecutive_use_count += 1;
            let key = selected.key.clone();
            drop(states);
            for ks in self
                .states
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter_mut()
            {
                if ks.key.id != selected_id {
                    ks.consecutive_use_count = 0;
                }
            }
            return Ok(key);
        }

        Err(GatewayError::AllKeysRateLimited(
            "All keys hit their per-minute request cap".into(),
        ))
    }

    /// Non-consuming probe: which keys could serve a request right now?
    ///
    /// A key qualifies when it is active, not account-locked, not in
    /// `exclude_ids`, and still under its per-minute cap. **Does not consume an
    /// RPM slot** — callers must follow up with [`Self::commit_pick`] on the key
    /// they actually use. This exists so a provider can look at the whole pool
    /// (e.g. to pick a key that also has a free concurrency slot) without
    /// burning its request budget on keys it never dials.
    pub fn available_key_ids(&self, exclude_ids: &[String]) -> Vec<String> {
        let now = Instant::now();
        self.gc(now);
        let states = self.states.lock().unwrap_or_else(|p| p.into_inner());
        states
            .iter()
            .filter(|ks| {
                if !ks.key.is_active {
                    return false;
                }
                if exclude_ids.contains(&ks.key.id) {
                    return false;
                }
                if ks.is_locked(now) {
                    return false;
                }
                if self.config.rpm > 0 {
                    let used = ks
                        .recent_picks
                        .iter()
                        .filter(|t| now.duration_since(**t) < RPM_WINDOW)
                        .count() as u32;
                    if used >= self.config.rpm {
                        return false;
                    }
                }
                true
            })
            .map(|ks| ks.key.id.clone())
            .collect()
    }

    /// Consume an RPM slot for `key_id` and return the key.
    ///
    /// The window is re-checked atomically under the lock, so two concurrent
    /// callers cannot both slip past the last free slot. Slots are charged HERE
    /// — at the moment a key is actually dialled upstream — not during a probe,
    /// so a request that never reached upstream costs no budget.
    pub fn commit_pick(&self, key_id: &str) -> Result<ApiKey, GatewayError> {
        let now = Instant::now();
        let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
        let ks = states
            .iter_mut()
            .find(|s| s.key.id == key_id)
            .ok_or_else(|| GatewayError::NoAvailableKeys("Selected key disappeared".into()))?;

        if !ks.key.is_active || ks.is_locked(now) {
            return Err(GatewayError::NoAvailableKeys(
                "Key locked or deactivated".into(),
            ));
        }

        if self.config.rpm > 0 {
            ks.recent_picks
                .retain(|t| now.duration_since(*t) < RPM_WINDOW);
            if ks.recent_picks.len() as u32 >= self.config.rpm {
                return Err(GatewayError::AllKeysRateLimited(
                    "Key hit its per-minute request cap".into(),
                ));
            }
            ks.recent_picks.push_back(now);
        }

        ks.last_used_at = Some(now);
        ks.consecutive_use_count += 1;
        let key = ks.key.clone();
        Ok(key)
    }

    /// Mark success on a key: unlock, reset backoff, reset consecutive count.
    /// Also persists the recovery to DB so the key appears active after restart.
    pub fn mark_success(&self, key_id: &str) {
        if let Ok(mut states) = self.states.lock() {
            if let Some(ks) = states.iter_mut().find(|s| s.key.id == key_id) {
                ks.locked_at = None;
                ks.locked_until = None;
                ks.backoff_level = 0;
                ks.consecutive_error_count = 0; // reset on success
                ks.lock_reason.clear();
                // Clear ONLY expired + current-model model locks.
                // (9router clears just the current model + expired ones on success.)
                let now = Instant::now();
                ks.model_locks.retain(|_, expiry| now < *expiry);
            }
        }
        // Persist to DB: clear lock state, mark last_error_at as "recovered now"
        if let Some(pool) = &self.db_pool {
            let pool = pool.clone();
            let kid = key_id.to_string();
            let now_iso = chrono::Utc::now().to_rfc3339();
            tokio::spawn(async move {
                let _ = sqlx::query(
                    "UPDATE api_keys SET locked_until = NULL, last_error_status = NULL, \
                     last_error_message = NULL, last_error_at = $2, \
                     backoff_level = 0 WHERE id = $1",
                )
                .bind(&kid)
                .bind(&now_iso)
                .execute(&pool)
                .await;
            });
        }
    }

    /// Lock a key after error (account-level). Calls `lock_key_for_model` with `None`.
    pub fn lock_key(&self, key_id: &str, status: u16, reason: String) {
        self.lock_key_for_model(key_id, None, status, reason);
    }

    /// Apply a fixed temporary cooldown without incrementing the failure counter
    /// or allowing this transient status to auto-deactivate the key.
    pub fn cooldown_key(&self, key_id: &str, status: u16, reason: String, duration: Duration) {
        let now = Instant::now();
        let expiry = now
            .checked_add(duration)
            .unwrap_or(now + Duration::from_secs(900));
        let cooldown_secs = duration.as_secs();
        let readable = if let Ok(v) = serde_json::from_str::<serde_json::Value>(&reason) {
            v["error"]["message"]
                .as_str()
                .map(str::to_string)
                .or_else(|| v["error"].as_str().map(str::to_string))
                .or_else(|| v["message"].as_str().map(str::to_string))
                .unwrap_or_else(|| {
                    reason
                        .split('{')
                        .next()
                        .unwrap_or(&reason)
                        .trim()
                        .to_string()
                })
        } else {
            reason
                .split('{')
                .next()
                .unwrap_or(&reason)
                .trim()
                .to_string()
        };

        {
            let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ks) = states.iter_mut().find(|s| s.key.id == key_id) {
                ks.locked_at = Some(now);
                ks.locked_until = Some(expiry);
                ks.lock_reason = format!(
                    "HTTP {} — {} (temporary cooldown {}s)",
                    status, readable, cooldown_secs
                );
                // Deliberately preserve is_active, consecutive_error_count and backoff_level.
            }
        }

        tracing::warn!(
            "Key '{}' temporarily cooled down for {} on '{}' for {}s",
            key_id,
            status,
            "<account>",
            cooldown_secs
        );

        if let Some(pool) = &self.db_pool {
            let pool = pool.clone();
            let kid = key_id.to_string();
            let status = status as i64;
            let message = readable;
            let lock_until =
                (chrono::Utc::now() + chrono::Duration::seconds(cooldown_secs as i64)).to_rfc3339();
            let now_iso = chrono::Utc::now().to_rfc3339();
            tokio::spawn(async move {
                let _ = sqlx::query(
                    "UPDATE api_keys SET locked_until = $1, last_error_status = $2, \
                     last_error_message = $3, last_error_at = $4 WHERE id = $5",
                )
                .bind(&lock_until)
                .bind(status)
                .bind(&message)
                .bind(&now_iso)
                .bind(&kid)
                .execute(&pool)
                .await;
            });
        }
    }

    /// Lock a key for a specific model after error.
    /// `model=None` means account-level lock (all models).
    /// `model=Some(...)` means only that model is locked on this key.
    pub fn lock_key_for_model(
        &self,
        key_id: &str,
        model: Option<&str>,
        status: u16,
        reason: String,
    ) {
        let now = Instant::now();
        let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());

        // Compute cooldown
        let (cooldown_secs, new_backoff) = match status {
            401 | 402 | 403 => (self.config.auth_cooldown_secs, 0u32),
            429 => {
                let current_level = states
                    .iter()
                    .find(|s| s.key.id == key_id)
                    .map(|s| s.backoff_level)
                    .unwrap_or(0);
                let level = current_level.min(15);
                let cooldown = (self.config.rate_limit_backoff_base as u64)
                    .saturating_mul(1u64 << level)
                    .min(self.config.rate_limit_backoff_max);
                (cooldown, level + 1)
            }
            _ => (self.config.transient_cooldown_secs, 0u32),
        };

        let expiry = now
            .checked_add(Duration::from_secs(cooldown_secs))
            .unwrap_or(now + Duration::from_secs(30));

        let readable = if let Ok(v) = serde_json::from_str::<serde_json::Value>(&reason) {
            v["error"]["message"]
                .as_str()
                .map(|s| s.to_string())
                .or_else(|| v["error"].as_str().map(|s| s.to_string()))
                .or_else(|| v["message"].as_str().map(|s| s.to_string()))
                .unwrap_or_else(|| {
                    reason
                        .split('{')
                        .next()
                        .unwrap_or(&reason)
                        .trim()
                        .to_string()
                })
        } else {
            reason
                .split('{')
                .next()
                .unwrap_or(&reason)
                .trim()
                .to_string()
        };

        if let Some(ks) = states.iter_mut().find(|s| s.key.id == key_id) {
            if let Some(model_id) = model {
                // Per-model lock
                ks.model_locks.insert(model_id.to_string(), expiry);
            } else {
                // Account-level lock — increment error counter
                ks.locked_at = Some(now);
                ks.locked_until = Some(expiry);
                ks.backoff_level = new_backoff;
                ks.consecutive_error_count += 1;
                ks.lock_reason = format!(
                    "HTTP {} — {} (cooldown {}s, backoff_level={}, errors={})",
                    status, readable, cooldown_secs, new_backoff, ks.consecutive_error_count
                );
            }
        }

        // Auto-deactivate if consecutive errors exceed threshold
        let auto_deactivated = {
            let mut deactivate = false;
            if model.is_none() {
                if let Some(ks) = states.iter().find(|s| s.key.id == key_id) {
                    if ks.consecutive_error_count >= AUTO_DEACTIVATE_THRESHOLD {
                        deactivate = true;
                    }
                }
            }
            if deactivate {
                if let Some(ks) = states.iter_mut().find(|s| s.key.id == key_id) {
                    ks.key.is_active = false;
                }
            }
            deactivate
        };

        let target = model.unwrap_or("<account>");
        tracing::warn!(
            "Key '{}' locked for {} on '{}' for {}s (backoff={}){}",
            key_id,
            target,
            status,
            cooldown_secs,
            new_backoff,
            if auto_deactivated {
                " — AUTO-DEACTIVATED"
            } else {
                ""
            }
        );

        // Persist to DB
        let now_iso = chrono::Utc::now().to_rfc3339();
        let expires_iso = if cooldown_secs > 0 {
            let dur = chrono::Duration::seconds(cooldown_secs as i64);
            Some((chrono::Utc::now() + dur).to_rfc3339())
        } else {
            None
        };
        if let Some(pool) = &self.db_pool {
            let pool = pool.clone();
            let kid = key_id.to_string();
            let lock_until = expires_iso;
            let st = status as i64;
            let msg = readable.clone();
            let bl = new_backoff as i64;
            let will_deactivate = auto_deactivated;
            tokio::spawn(async move {
                let _ = sqlx::query(
                    "UPDATE api_keys SET locked_until = $1, last_error_status = $2, \
                     last_error_message = $3, last_error_at = $4, \
                     backoff_level = $5, consecutive_error_count = CASE WHEN $6 THEN consecutive_error_count + 1 ELSE consecutive_error_count END, \
                     is_active = CASE WHEN $7 THEN false ELSE is_active END \
                     WHERE id = $8"
                )
                .bind(&lock_until)
                .bind(st)
                .bind(&msg)
                .bind(&now_iso)
                .bind(bl)
                .bind(true)  // always bump on lock (in-memory already incremented)
                .bind(will_deactivate)
                .bind(&kid)
                .execute(&pool)
                .await;
            });
        }
    }

    /// Get active count (keys not locked at account level).
    pub fn active_count(&self) -> usize {
        let now = Instant::now();
        let states = self.states.lock().unwrap_or_else(|p| p.into_inner());
        states.iter().filter(|s| !s.is_locked(now)).count()
    }

    /// Total keys.
    pub fn total_count(&self) -> usize {
        self.states.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Manually toggle key active state. Called from FE /keys/:id/toggle endpoint.
    /// `true` = enable (active), `false` = disable. Also resets the error counter
    /// when re-enabling, since admin override is treated as a fresh start.
    pub fn set_active(&self, key_id: &str, active: bool) -> Result<(), GatewayError> {
        let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
        let ks = states
            .iter_mut()
            .find(|s| s.key.id == key_id)
            .ok_or_else(|| GatewayError::ProviderError(format!("Key not found: {}", key_id)))?;
        ks.key.is_active = active;
        if active {
            // Reset error state on manual re-enable.
            ks.consecutive_error_count = 0;
            ks.locked_at = None;
            ks.locked_until = None;
            ks.backoff_level = 0;
            ks.lock_reason.clear();
            ks.model_locks.clear();
        }
        Ok(())
    }

    /// Key IDs managed.
    pub fn key_ids(&self) -> Vec<String> {
        self.states
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.key.id.clone())
            .collect()
    }

    /// All currently locked keys with remaining cooldown info.
    pub fn locked_keys(&self) -> Vec<(String, u64, String)> {
        let now = Instant::now();
        let states = self.states.lock().unwrap_or_else(|p| p.into_inner());
        states
            .iter()
            .filter_map(|s| {
                let remaining = match s.locked_until {
                    Some(expiry) if expiry > now => expiry.duration_since(now).as_secs(),
                    _ => return None,
                };
                Some((s.key.id.clone(), remaining, s.lock_reason.clone()))
            })
            .collect()
    }
}

#[cfg(test)]
mod rpm_tests {
    use super::*;
    use crate::db::models::ApiKey;

    fn mk_key(i: usize) -> ApiKey {
        ApiKey {
            id: format!("k{i}"),
            provider_id: "sop".into(),
            key_value: format!("sk-{i}"),
            label: None,
            is_active: true,
            last_used_at: None,
            consecutive_use_count: 0,
            consecutive_error_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    #[test]
    fn temporary_429_cooldown_does_not_increment_errors_or_deactivate() {
        let km = KeyManager::new(vec![mk_key(0)], "frp");
        km.cooldown_key("k0", 429, "rate limited".into(), Duration::from_secs(900));

        let states = km.states.lock().unwrap();
        let state = states.iter().find(|state| state.key.id == "k0").unwrap();
        assert!(
            state.key.is_active,
            "429 cooldown must not deactivate the key"
        );
        assert_eq!(
            state.consecutive_error_count, 0,
            "429 cooldown must not count toward deactivation"
        );
        assert_eq!(
            state.backoff_level, 0,
            "429 cooldown is fixed, not exponential"
        );
        let remaining = state
            .locked_until
            .unwrap()
            .duration_since(Instant::now())
            .as_secs();
        assert!(
            (899..=900).contains(&remaining),
            "expected ~900s cooldown, got {remaining}s"
        );
    }

    // With rpm=1 and one key, the first pick succeeds and the second (same
    // minute) is refused as AllKeysRateLimited.
    #[test]
    fn rpm_cap_one_key() {
        let km = KeyManager::new(vec![mk_key(0)], "sop").with_rpm(1);
        assert!(
            km.next_excluding(None, &[]).is_ok(),
            "first request allowed"
        );
        match km.next_excluding(None, &[]) {
            Err(GatewayError::AllKeysRateLimited(_)) => {}
            other => panic!("expected AllKeysRateLimited, got {other:?}"),
        }
    }

    // Two keys, rpm=1: two requests spread across both keys then saturated.
    #[test]
    fn rpm_spreads_across_keys() {
        let km = KeyManager::new(vec![mk_key(0), mk_key(1)], "sop").with_rpm(1);
        let a = km.next_excluding(None, &[]).expect("key 1");
        let b = km.next_excluding(None, &[]).expect("key 2");
        assert_ne!(a.id, b.id, "second pick must use the other key");
        assert!(matches!(
            km.next_excluding(None, &[]),
            Err(GatewayError::AllKeysRateLimited(_))
        ));
    }

    // rpm=0 disables the cap entirely.
    #[test]
    fn rpm_zero_disables() {
        let km = KeyManager::new(vec![mk_key(0)], "sop").with_rpm(0);
        for _ in 0..100 {
            assert!(km.next_excluding(None, &[]).is_ok());
        }
    }

    // Probing the pool must NOT consume RPM budget — a key that is looked at
    // and then skipped (no concurrency slot) must still have its full quota.
    #[test]
    fn available_key_ids_does_not_consume_rpm() {
        let km = KeyManager::new(vec![mk_key(0)], "sop").with_rpm(1);
        for _ in 0..10 {
            let ids = km.available_key_ids(&[]);
            assert_eq!(ids, vec!["k0".to_string()], "probe keeps the key eligible");
        }
        assert!(km.commit_pick("k0").is_ok(), "first dial charges quota");
        assert!(
            km.available_key_ids(&[]).is_empty(),
            "after the dial the key is at its cap"
        );
        assert!(
            matches!(
                km.commit_pick("k0"),
                Err(GatewayError::AllKeysRateLimited(_))
            ),
            "second dial in the same minute is refused"
        );
    }

    // commit_pick respects exclusion and lock state; rpm=0 never caps.
    #[test]
    fn commit_pick_handles_locks_and_unlimited() {
        let km = KeyManager::new(vec![mk_key(0), mk_key(1)], "sop").with_rpm(0);
        let ids = km.available_key_ids(&["k0".to_string()]);
        assert_eq!(ids, vec!["k1".to_string()], "excluded key not offered");
        for _ in 0..100 {
            assert!(km.commit_pick("k1").is_ok(), "rpm=0 never caps");
        }
        km.lock_key("k1", 401, "dead".into());
        assert!(
            !km.available_key_ids(&[]).contains(&"k1".to_string()),
            "locked key disappears from availability"
        );
        assert!(
            km.commit_pick("k1").is_err(),
            "locked key cannot be dialled"
        );
    }
}
