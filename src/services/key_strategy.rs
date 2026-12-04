use crate::providers::key_manager::KeyState;

/// Context passed to strategy's `select` — current key states + model filter.
pub struct StrategyCtx<'a> {
    /// All keys managed by this KeyManager, in creation order.
    pub keys: &'a [KeyState],
    /// IDs to exclude (e.g. keys that just failed in this request).
    pub exclude_ids: &'a [String],
    /// Model to check model-level locks against.
    pub model: Option<&'a str>,
    /// Current timestamp (instant) for lock expiry checks.
    pub now: std::time::Instant,
}

/// A key selection strategy.
///
/// - `FillFirst`: pick first available (priority-sorted). Default.
/// - `RoundRobin`: sticky round-robin with consecutive-use tracking.
pub trait KeyStrategy: Send + Sync {
    fn select<'a>(&self, ctx: &StrategyCtx<'a>) -> Option<&'a KeyState>;
    fn box_clone(&self) -> Box<dyn KeyStrategy>;
}

// ── FillFirst ──────────────────────────────────────────────

#[derive(Clone, Default)]
pub struct FillFirst;

impl KeyStrategy for FillFirst {
    fn select<'a>(&self, ctx: &StrategyCtx<'a>) -> Option<&'a KeyState> {
        ctx.keys.iter().find(|k| {
            if !k.key.is_active { return false; }       // skip deactivated
            if ctx.exclude_ids.contains(&k.key.id) {
                return false;
            }
            if k.is_locked(ctx.now) {
                return false;
            }
            if let Some(model) = ctx.model {
                if k.is_model_locked(model, ctx.now) {
                    return false;
                }
            }
            true
        })
    }

    fn box_clone(&self) -> Box<dyn KeyStrategy> {
        Box::new(self.clone())
    }
}

// ── RoundRobin (Sticky) ─────────────────────────────────────

#[derive(Clone)]
pub struct RoundRobin {
    /// How many consecutive uses on the same key before rotating.
    pub sticky_limit: u32,
}

impl RoundRobin {
    pub fn new(sticky_limit: u32) -> Self {
        Self { sticky_limit }
    }
}

impl KeyStrategy for RoundRobin {
    fn select<'a>(&self, ctx: &StrategyCtx<'a>) -> Option<&'a KeyState> {
        // Filter available: not excluded, not locked, not model-locked
        let available: Vec<&KeyState> = ctx.keys.iter().filter(|k| {
            if !k.key.is_active { return false; }       // skip deactivated
            if ctx.exclude_ids.contains(&k.key.id) {
                return false;
            }
            if k.is_locked(ctx.now) {
                return false;
            }
            if let Some(model) = ctx.model {
                if k.is_model_locked(model, ctx.now) {
                    return false;
                }
            }
            true
        }).collect();

        if available.is_empty() {
            return None;
        }
        if available.len() == 1 {
            return Some(available[0]);
        }

        // Sticky: sort by last_used_at (most recent first).
        //
        // The fallback instant MUST be a single snapshot. Calling
        // `Instant::now()` inside the comparator hands every comparison a
        // different value, so `cmp(a, b)` stops being the mirror of
        // `cmp(b, a)` — Rust's sort detects the non-total order and panics
        // ("comparison function does not correctly implement a total order").
        // Keys that were never used (`last_used_at = None`) hit this on every
        // comparison, which is why adding fresh keys to a provider detonated
        // it (sop, 2026-12-01).
        let now = ctx.now;
        let mut sorted = available.clone();
        sorted.sort_by(|a, b| {
            b.last_used_at
                .unwrap_or(now)
                .cmp(&a.last_used_at.unwrap_or(now))
        });

        let current = sorted[0];
        let count = current.consecutive_use_count;

        if current.last_used_at.is_some() && count < self.sticky_limit as i64 {
            // Stay with current — sticky
            Some(current)
        } else {
            // Rotate to least recently used
            let lru = sorted
                .iter()
                .min_by_key(|k| k.last_used_at.unwrap_or(now));
            lru.copied()
        }
    }

    fn box_clone(&self) -> Box<dyn KeyStrategy> {
        Box::new(self.clone())
    }
}

/// Helper to build the default strategy from a config string.
pub fn strategy_from_config(name: &str, sticky_limit: u32) -> Box<dyn KeyStrategy> {
    match name {
        "fill-first" => Box::new(FillFirst),
        _ => Box::new(RoundRobin::new(sticky_limit)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::models::ApiKey;
    use std::time::Instant;

    fn fresh_state(i: usize) -> KeyState {
        KeyState {
            key: ApiKey {
                id: format!("key_{i}"),
                provider_id: "sop".into(),
                key_value: format!("sk-{i}"),
                label: None,
                is_active: true,
                last_used_at: None,
                consecutive_use_count: 0,
                consecutive_error_count: 0,
                created_at: String::new(),
                updated_at: String::new(),
            },
            locked_at: None,
            locked_until: None,
            backoff_level: 0,
            consecutive_use_count: 0,
            consecutive_error_count: 0,
            // Never used: the exact condition that used to make the
            // comparator call Instant::now() on both sides.
            last_used_at: None,
            model_locks: std::collections::HashMap::new(),
            lock_reason: String::new(),
            recent_picks: std::collections::VecDeque::new(),
        }
    }

    /// Regression (sop 2026-12-01): with 27+ never-used keys the old
    /// comparator evaluated `Instant::now()` per comparison, violating total
    /// order and panicking inside `sort_by`. Repeated selection over a large
    /// pool of fresh keys must stay panic-free and always return a key.
    #[test]
    fn round_robin_over_never_used_keys_is_total_order() {
        let states: Vec<KeyState> = (0..40).map(fresh_state).collect();
        let strategy = RoundRobin::new(3);
        for _ in 0..50 {
            let ctx = StrategyCtx {
                keys: &states,
                exclude_ids: &[],
                model: Some("GLM-5.2"),
                now: Instant::now(),
            };
            let picked = strategy.select(&ctx);
            assert!(picked.is_some(), "selection must always find a key");
        }
    }
}
