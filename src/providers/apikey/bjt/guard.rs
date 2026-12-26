//! Local sliding-window spam/reseller protection for BJT.
//!
//! The guard is deliberately provider-local and never locks a credential. It
//! admits a request only when both configured caps allow it; rejected requests
//! are not recorded, so a caller cannot spend more budget by retrying a denied
//! request.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const DEFAULT_WINDOW_SECS: u64 = 600;
pub const DEFAULT_MAX_REQUESTS: usize = 40;
pub const DEFAULT_MAX_MODELS: usize = 3;

type Entry = (Instant, String);

/// Thread-safe sliding-window request and model-diversity guard.
pub struct BjtGuard {
    window: Duration,
    max_requests: usize,
    max_models: usize,
    entries: Mutex<VecDeque<Entry>>,
}

impl BjtGuard {
    pub fn from_env() -> Self {
        let window_secs = env_u64("NUV_BJT_WINDOW_SECS", DEFAULT_WINDOW_SECS);
        let max_requests = env_usize("NUV_BJT_MAX_REQ_PER_WINDOW", DEFAULT_MAX_REQUESTS);
        let max_models = env_usize("NUV_BJT_MAX_MODELS_PER_WINDOW", DEFAULT_MAX_MODELS);
        let guard = Self::new(window_secs, max_requests, max_models);
        tracing::info!(
            window_secs = guard.window.as_secs(),
            max_requests = guard.max_requests,
            max_models = guard.max_models,
            "BJT local spam guard configured (0 disables a cap)"
        );
        guard
    }

    pub fn new(window_secs: u64, max_requests: usize, max_models: usize) -> Self {
        Self {
            window: Duration::from_secs(window_secs.max(1)),
            max_requests,
            max_models,
            entries: Mutex::new(VecDeque::new()),
        }
    }

    /// Record an admitted request, or return a local 429 reason.
    pub fn admit(&self, model: &str) -> Result<(), String> {
        let now = Instant::now();
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.expire(&mut entries, now);

        if self.max_requests > 0 && entries.len() >= self.max_requests {
            return Err(format!(
                "BJT local spam guard: {} requests in the last {}s (cap {})",
                entries.len(),
                self.window.as_secs(),
                self.max_requests
            ));
        }

        let is_new_model = !entries.iter().any(|(_, seen)| seen == model);
        let distinct_models = entries
            .iter()
            .map(|(_, seen)| seen.as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();
        if is_new_model && self.max_models > 0 && distinct_models >= self.max_models {
            return Err(format!(
                "BJT local spam guard: {} distinct models in the last {}s (cap {})",
                distinct_models + 1,
                self.window.as_secs(),
                self.max_models
            ));
        }

        entries.push_back((now, model.to_string()));
        Ok(())
    }

    #[cfg(test)]
    fn snapshot(&self) -> (usize, usize) {
        let now = Instant::now();
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.expire(&mut entries, now);
        let models = entries
            .iter()
            .map(|(_, model)| model.as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();
        (entries.len(), models)
    }

    fn expire(&self, entries: &mut VecDeque<Entry>, now: Instant) {
        while entries
            .front()
            .is_some_and(|(at, _)| now.duration_since(*at) >= self.window)
        {
            entries.pop_front();
        }
    }
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_cap_rejects_without_consuming_budget() {
        let guard = BjtGuard::new(600, 2, 10);
        assert!(guard.admit("m1").is_ok());
        assert!(guard.admit("m1").is_ok());
        assert!(guard.admit("m1").is_err());
        assert_eq!(guard.snapshot(), (2, 1));
    }

    #[test]
    fn distinct_model_cap_allows_repeats() {
        let guard = BjtGuard::new(600, 100, 2);
        assert!(guard.admit("m1").is_ok());
        assert!(guard.admit("m2").is_ok());
        assert!(guard.admit("m1").is_ok());
        assert!(guard.admit("m3").is_err());
        assert_eq!(guard.snapshot(), (3, 2));
    }

    #[test]
    fn entries_expire_from_sliding_window() {
        let guard = BjtGuard::new(1, 1, 1);
        assert!(guard.admit("m1").is_ok());
        assert!(guard.admit("m1").is_err());
        std::thread::sleep(Duration::from_millis(1_050));
        assert!(guard.admit("m2").is_ok());
        assert_eq!(guard.snapshot(), (1, 1));
    }

    #[test]
    fn zero_caps_disable_each_limit() {
        let guard = BjtGuard::new(600, 0, 0);
        for model in ["m1", "m2", "m3", "m4", "m5"] {
            assert!(guard.admit(model).is_ok());
        }
        assert_eq!(guard.snapshot(), (5, 5));
    }
}
