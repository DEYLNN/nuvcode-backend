//! Per-key concurrency limiting, shared across providers.
//!
//! Some upstreams cap how many requests one key may have **in flight at the same
//! time** (Megaseek: ~3, Baruna Dev: ~3 with `429 capacity_exhausted`). That is
//! a different axis from the per-minute request budget in
//! `KeyManager::with_rpm`: a burst of three simultaneous requests never trips a
//! 45/min window, so the RPM guard alone cannot stop the 429s.
//!
//! `ConcurrencyTracker` counts in-flight requests per key id and hands out a
//! `ConcurrencyGuard` that decrements on drop, so the count self-heals even when
//! a request fails early. Providers hold the guard for the whole lifetime of the
//! request (for streams: until the stream itself is dropped).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

/// How often a waiting caller re-checks for a free slot.
const WAIT_POLL: Duration = Duration::from_millis(20);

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

    /// Whether the cap is disabled (limit 0 = unlimited).
    pub fn is_unlimited(&self) -> bool {
        self.limit == 0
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

    /// Take a slot, WAITING (up to `max_wait`) for one to free up instead of
    /// failing immediately. This is what turns a burst into a queue rather than
    /// a wall of 429s. Returns `None` only when the wait budget is exhausted.
    pub async fn acquire_wait(
        &self,
        key_id: &str,
        max_wait: Duration,
    ) -> Option<ConcurrencyGuard> {
        if self.limit == 0 {
            return self.try_acquire(key_id);
        }
        let deadline = Instant::now() + max_wait;
        loop {
            if let Some(guard) = self.try_acquire(key_id) {
                return Some(guard);
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(WAIT_POLL).await;
        }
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

    /// Sum of in-flight requests across every tracked key (for logs).
    pub fn total_inflight(&self) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .sum()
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
        assert!(!t.has_slot("k"));
        drop(g1);
        assert!(t.has_slot("k"));
        let g3 = t.try_acquire("k").expect("slot freed after drop");
        assert_eq!(t.current("k"), 2);
        drop(g2);
        drop(g3);
        assert_eq!(t.current("k"), 0);
        assert_eq!(t.total_inflight(), 0);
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
        assert!(t.has_slot("k"));
        assert!(t.is_unlimited());
    }

    #[tokio::test]
    async fn acquire_wait_queues_until_slot_frees() {
        let t = ConcurrencyTracker::new(1);
        let held = t.try_acquire("k").expect("first");
        let t2 = t.clone();
        let waiter = tokio::spawn(async move {
            t2.acquire_wait("k", Duration::from_secs(2)).await.is_some()
        });
        tokio::time::sleep(Duration::from_millis(80)).await;
        drop(held); // free the slot → waiter should win
        assert!(waiter.await.expect("join"), "waiter obtains slot after free");
        assert_eq!(t.current("k"), 0, "guard dropped at end of waiter");
    }

    #[tokio::test]
    async fn acquire_wait_times_out_when_saturated() {
        let t = ConcurrencyTracker::new(1);
        let _held = t.try_acquire("k").expect("first");
        let got = t.acquire_wait("k", Duration::from_millis(100)).await;
        assert!(got.is_none(), "must give up when the wait budget expires");
    }
}
