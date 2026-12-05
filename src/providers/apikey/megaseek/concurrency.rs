//! Per-key concurrency limiter for Megaseek.
//!
//! Megaseek caps each account at a small number of in-flight requests (observed
//! limit: 3 concurrent per key) in addition to a per-minute request budget. A
//! 4th simultaneous request on the same key gets 429.
//!
//! This tracker counts in-flight requests per key id. `try_acquire` returns a
//! guard that decrements on drop, so the count self-heals even if a request
//! returns early with an error. Providers use it to only pick a key that still
//! has a free slot.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Shared per-key in-flight counter. Cloneable (Arc inside).
#[derive(Clone, Default)]
pub struct ConcurrencyTracker {
    limit: usize,
    inflight: Arc<Mutex<HashMap<String, usize>>>,
}

/// RAII guard: decrements the key's in-flight count when dropped.
pub struct ConcurrencyGuard {
    key_id: String,
    inflight: Arc<Mutex<HashMap<String, usize>>>,
}

impl Drop for ConcurrencyGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.inflight.lock() {
            if let Some(n) = map.get_mut(&self.key_id) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    map.remove(&self.key_id);
                }
            }
        }
    }
}

impl ConcurrencyTracker {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            inflight: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Whether the key currently has a free slot (limit 0 = unlimited).
    pub fn has_slot(&self, key_id: &str) -> bool {
        if self.limit == 0 {
            return true;
        }
        let map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        map.get(key_id).copied().unwrap_or(0) < self.limit
    }

    /// Try to take a slot for `key_id`. Returns a guard on success, `None` if
    /// the key is already at its limit (limit 0 = unlimited, always succeeds).
    pub fn try_acquire(&self, key_id: &str) -> Option<ConcurrencyGuard> {
        if self.limit == 0 {
            return Some(ConcurrencyGuard {
                key_id: key_id.to_string(),
                inflight: self.inflight.clone(),
            });
        }
        let mut map = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        let n = map.entry(key_id.to_string()).or_insert(0);
        if *n >= self.limit {
            return None;
        }
        *n += 1;
        Some(ConcurrencyGuard {
            key_id: key_id.to_string(),
            inflight: self.inflight.clone(),
        })
    }

    /// Current in-flight count for a key (for logs/admin).
    pub fn current(&self, key_id: &str) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key_id)
            .copied()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_limit() {
        let t = ConcurrencyTracker::new(2);
        let g1 = t.try_acquire("k").expect("1st");
        let g2 = t.try_acquire("k").expect("2nd");
        assert_eq!(t.current("k"), 2);
        assert!(t.try_acquire("k").is_none(), "3rd must be refused");
        drop(g1);
        let g3 = t.try_acquire("k").expect("slot freed after drop");
        assert_eq!(t.current("k"), 2);
        drop(g2);
        drop(g3);
        assert_eq!(t.current("k"), 0);
    }

    #[test]
    fn independent_per_key() {
        let t = ConcurrencyTracker::new(1);
        let g1 = t.try_acquire("a").expect("key a");
        assert!(t.try_acquire("a").is_none());
        assert!(t.try_acquire("b").is_some(), "key b unaffected");
        drop(g1);
    }

    #[test]
    fn zero_means_unlimited() {
        let t = ConcurrencyTracker::new(0);
        let _a = t.try_acquire("k");
        let _b = t.try_acquire("k");
        let _c = t.try_acquire("k");
        assert_eq!(t.current("k"), 0, "unlimited mode does not count");
    }
}
