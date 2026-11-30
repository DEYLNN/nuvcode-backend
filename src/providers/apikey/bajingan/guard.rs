//! Local SpamGuard-style limiter for Bajingan Tech.
//!
//! Upstream auto-bans a key when it detects what it calls a "reseller pattern":
//! a burst of requests AND a spread of distinct models inside a short window
//! (observed ban: 6-8 distinct models at 80 requests / 10 min, plan 45 RPM).
//!
//! The gateway cannot see that heuristic, so this module keeps a conservative
//! local budget well below the observed trigger. When the budget is exhausted the
//! provider refuses the request *before* touching upstream, returning 429 so a
//! combo simply falls through to its next tier. The key is never locked — this is
//! a self-throttle, not a credential problem.
//!
//! Scope: this limiter is intentionally local to the `bajingan` provider folder so
//! no other provider's behaviour changes.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Sliding window the upstream heuristic looks at.
pub const WINDOW_SECS: u64 = 600;

/// Conservative request budget. Upstream banned at 80/10m, so 40 leaves 50%
/// headroom for retries and concurrent callers.
pub const DEFAULT_MAX_REQUESTS: usize = 40;

/// Conservative model-diversity budget. Upstream banned at 6-8 distinct models,
/// so 3 keeps the key far below the "reseller" shape.
pub const DEFAULT_MAX_MODELS: usize = 3;

/// One admitted request inside the window.
type Entry = (Instant, String);

/// Sliding-window guard over (request count, distinct models).
pub struct ResellerGuard {
    window: Duration,
    max_requests: usize,
    max_models: usize,
    entries: Mutex<VecDeque<Entry>>,
}

impl ResellerGuard {
    /// Build from `NUV_BJT_MAX_REQ_PER_WINDOW` / `NUV_BJT_MAX_MODELS_PER_WINDOW`,
    /// falling back to the defaults above. `0` disables that particular cap.
    pub fn from_env() -> Self {
        let window_secs = env_usize("NUV_BJT_WINDOW_SECS", WINDOW_SECS as usize);
        let max_requests = env_usize("NUV_BJT_MAX_REQ_PER_WINDOW", DEFAULT_MAX_REQUESTS);
        let max_models = env_usize("NUV_BJT_MAX_MODELS_PER_WINDOW", DEFAULT_MAX_MODELS);
        let window = Duration::from_secs(window_secs.max(1) as u64);
        let guard = Self::new(window, max_requests, max_models);
        tracing::info!(
            "BJT GUARD: window={}s max_requests={} max_distinct_models={} (0 = cap off)",
            guard.window.as_secs(),
            guard.max_requests,
            guard.max_models
        );
        guard
    }

    /// Effective config, for logs and tests.
    pub fn limits(&self) -> (u64, usize, usize) {
        (self.window.as_secs(), self.max_requests, self.max_models)
    }

    pub fn new(window: Duration, max_requests: usize, max_models: usize) -> Self {
        Self {
            window,
            max_requests,
            max_models,
            entries: Mutex::new(VecDeque::new()),
        }
    }

    /// Admit one request for `model`, or reject it with a human-readable reason.
    /// The request is recorded only when admitted, so a rejected call does not
    /// consume budget (it never reached upstream anyway).
    pub fn admit(&self, model: &str) -> Result<(), String> {
        let now = Instant::now();
        let mut q = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        self.expire(&mut q, now);

        let used_requests = q.len();
        if self.max_requests > 0 && used_requests >= self.max_requests {
            return Err(format!(
                "local spam-guard: {} requests in the last {}s (cap {}, upstream bans around 80/10m) — \
                 refusing to protect the key from auto-ban",
                used_requests,
                self.window.as_secs(),
                self.max_requests
            ));
        }

        let mut models: Vec<&str> = q.iter().map(|(_, m)| m.as_str()).collect();
        models.sort_unstable();
        models.dedup();
        let is_new_model = !models.contains(&model);
        let distinct_after = models.len() + usize::from(is_new_model);
        if is_new_model && self.max_models > 0 && distinct_after > self.max_models {
            return Err(format!(
                "local spam-guard: {} distinct models in the last {}s (cap {}, upstream bans at 6+) — \
                 refusing to protect the key from auto-ban",
                distinct_after,
                self.window.as_secs(),
                self.max_models
            ));
        }

        q.push_back((now, model.to_string()));
        Ok(())
    }

    /// (requests, distinct models) currently inside the window — for logs/admin.
    pub fn snapshot(&self) -> (usize, usize) {
        let now = Instant::now();
        let mut q = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        self.expire(&mut q, now);
        let mut models: Vec<&str> = q.iter().map(|(_, m)| m.as_str()).collect();
        models.sort_unstable();
        models.dedup();
        (q.len(), models.len())
    }

    fn expire(&self, q: &mut VecDeque<Entry>, now: Instant) {
        while let Some((at, _)) = q.front() {
            if now.duration_since(*at) > self.window {
                q.pop_front();
            } else {
                break;
            }
        }
    }
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard(max_req: usize, max_models: usize) -> ResellerGuard {
        ResellerGuard::new(Duration::from_secs(600), max_req, max_models)
    }

    #[test]
    fn allows_requests_below_both_caps() {
        let g = guard(3, 2);
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m2").is_ok());
        assert_eq!(g.snapshot(), (3, 2));
    }

    #[test]
    fn rejects_when_request_cap_reached() {
        let g = guard(2, 10);
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m1").is_ok());
        let err = g.admit("m1").expect_err("third request must be rejected");
        assert!(err.contains("requests in the last"), "got: {err}");
        // A rejected request must not consume budget.
        assert_eq!(g.snapshot().0, 2);
    }

    #[test]
    fn rejects_new_model_beyond_diversity_cap() {
        let g = guard(100, 2);
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m2").is_ok());
        let err = g
            .admit("m3")
            .expect_err("third distinct model must be rejected");
        assert!(err.contains("distinct models"), "got: {err}");
    }

    #[test]
    fn repeat_model_is_not_new_diversity() {
        let g = guard(100, 2);
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m2").is_ok());
        // Back to an already-seen model: allowed, diversity unchanged.
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m2").is_ok());
        assert_eq!(g.snapshot(), (4, 2));
    }

    #[test]
    fn budget_expires_with_the_window() {
        let g = ResellerGuard::new(Duration::from_millis(60), 2, 10);
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m1").is_ok());
        assert!(g.admit("m1").is_err(), "cap must bite inside the window");
        std::thread::sleep(Duration::from_millis(80));
        assert!(g.admit("m1").is_ok(), "window must slide after expiry");
        assert_eq!(g.snapshot(), (1, 1));
    }

    #[test]
    fn zero_caps_disable_the_guard() {
        let g = guard(0, 0);
        for i in 0..50 {
            assert!(g.admit(&format!("m{i}")).is_ok());
        }
    }
}
